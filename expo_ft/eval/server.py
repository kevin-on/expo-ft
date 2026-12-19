"""Persistent receive/save TUI; each eval owns a separate, disposable GPU process."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import threading
import time
import uuid

from expo_ft.dashboard import control_request, serve
from expo_ft.distributed.buffer import send_packet, receive_packet
from expo_ft.distributed.channel import Channel
from expo_ft.env.rollout_timing import format_rollout_metrics
from .checkpoint import load_base, manifest, location, read_file, save, BaseIdentity, within, weights_path, WEIGHTS_NAME, LEGACY_WEIGHTS_NAME


class Session:
    def __init__(self, base, root, validator=None):
        self.base, self.root, self.validator = base, Path(root), validator or BaseIdentity()
        self.lock = threading.RLock()
        self.mode, self.payload, self.meta = 'receive', None, None
        self.saved, self.notice, self.request = 'RAM only', 'Waiting for checkpoint', None
        self.saved_path = None
        self.error = None
        self.progress = None
        self.receive_armed = False

    def load_saved(self, path):
        """Load the startup checkpoint; trust an existing canonical disk copy."""
        path = weights_path(path)
        with self.lock:
            if self.mode != 'receive' or self.payload is not None:
                raise RuntimeError('Local checkpoint loading requires an empty idle session')
            self.receive_armed = True
            request = uuid.uuid4().hex
            self.offer(request, 600)
        try:
            self.accept(request, read_file(path))
        except BaseException:
            self.cancel(request, 'Local checkpoint load failed')
            raise
        with self.lock:
            step = location(self.root, self.meta)
            targets = (step / WEIGHTS_NAME, step / LEGACY_WEIGHTS_NAME)
            self.saved = 'Saved' if any(Path(path).resolve() == target.resolve() for target in targets) else 'Loaded from disk'
            self.saved_path = str(path) if self.saved == 'Saved' else None
            self.notice = str(path)

    def toggle_receive(self):
        with self.lock:
            if self.mode != 'receive': return False
            self.receive_armed = not self.receive_armed
            self.notice = ('One transfer allowed; incoming checkpoint replaces current RAM checkpoint'
                           if self.receive_armed else 'Reception locked')
            return True

    def offer(self, request, timeout):
        with self.lock:
            if self.mode != 'receive' or not self.receive_armed: return False
            self.receive_armed = False
            self.mode, self.request = 'receiving', request
            self.deadline = time.monotonic()+min(max(float(timeout),1),3600)
            self.notice = 'Sender exporting / transferring checkpoint'
            self.progress = None
            return True

    def cancel(self, request, reason):
        with self.lock:
            if request == self.request:
                self.mode, self.request, self.notice = 'receive', None, reason

    def accept(self, request, payload):
        try:
            meta = manifest(payload)['metadata']
            self.validator(self.base, payload)
            with self.lock:
                if self.mode != 'receiving' or self.request != request: raise ValueError('Expired transfer')
                old = self.payload
                self.payload, self.meta = payload, meta
                self.saved, self.mode, self.request = 'RAM only', 'receive', None
                self.saved_path = None
                self.notice = 'Checkpoint ready'
            if old is not None: old.close()
        except BaseException:
            payload.close()
            raise

    def begin_eval(self):
        with self.lock:
            if self.mode != 'receive' or self.payload is None: return False
            if self.saved != 'Saved':
                self.notice = 'Save checkpoint with S before starting eval'
                return False
            self.receive_armed = False
            self.mode, self.notice = 'eval', 'Loading model'
            return True

    def end_eval(self):
        with self.lock:
            self.mode, self.notice = 'receive', 'GPU process exited; checkpoint retained in RAM'

    def persist(self):
        with self.lock:
            if self.mode != 'receive' or self.payload is None: return False
            self.receive_armed = False
            if self.saved == 'Saved':
                # The immutable RAM checkpoint was already persisted in this
                # session. accept() invalidates this state on every replacement.
                self.notice = self.saved_path
                return True
            self.mode, self.saved = 'saving', 'Saving'
        try:
            path = save(self.payload,self.root)
        except Exception as exc:
            with self.lock: self.saved, self.notice, self.mode = 'Save failed', str(exc), 'receive'
            return False
        with self.lock:
            self.saved, self.notice, self.mode = 'Saved', str(path), 'receive'
            self.saved_path = str(path)
        return True

    def snapshot(self):
        with self.lock:
            return dict(mode=self.mode,meta=self.meta,saved=self.saved,notice=self.notice,progress=self.progress,
                        receive_armed=self.receive_armed, saved_path=self.saved_path)

    def close(self):
        if self.payload is not None: self.payload.close();self.payload=None


def receiver(channel, session, stop):
    discarded = set()
    try:
        while not stop.wait(.05):
            offer = channel.poll('eval-offer')
            if offer:
                request, data = offer
                admitted = session.offer(request,data.get('timeout',600))
                reason = ('Reception locked: press R on receiver to allow one transfer'
                          if session.mode == 'receive' else 'Eval server busy: '+session.mode)
                channel.send('eval-admission',request,dict(accepted=admitted,reason='' if admitted else reason))
                channel.flush()
            cancel = channel.poll('eval-cancel')
            if cancel:
                discarded.add(cancel[0])
                session.cancel(cancel[0],'Sender cancelled transfer')
            # Discard any late completed transfer from an expired/cancelled offer.
            for stale in tuple(discarded):
                abandoned = channel.poll_buffer('eval-weights',stale)
                if abandoned is not None:
                    abandoned.close();channel.release('eval-weights',stale);discarded.remove(stale)
            with session.lock:
                request = session.request
                expired = request is not None and time.monotonic()>session.deadline
            if request is None: continue
            if expired:
                discarded.add(request)
                session.cancel(request,'Transfer timed out; previous checkpoint retained')
                channel.send('eval-result',request,dict(accepted=False,reason='Transfer timed out'));continue
            buffer = channel.poll_buffer('eval-weights',request)
            if buffer is None:
                with session.lock: session.progress = channel.progress('eval-weights',request)
                continue
            try:
                session.accept(request,buffer)
                result=dict(accepted=True)
            except Exception as exc:
                session.cancel(request,str(exc));result=dict(accepted=False,reason=str(exc))
            finally: channel.release('eval-weights',request)
            channel.send('eval-result',request,result);channel.flush()
    except Exception as exc:
        session.error = str(exc)
        session.notice = 'Transport error: '+str(exc)


def prepare_output(session, options):
    stamp = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S-%f')
    eval_id = session.meta['training_run_id'][:100]+'-'+stamp
    relative = 'eval/'+eval_id
    output = within(session.root,relative)
    output.mkdir(parents=True,exist_ok=False)
    for folder in ('config','logs','cube-records'):
        (output/folder).mkdir()
    record = dict(run_id=eval_id,training_run_id=session.meta['training_run_id'],
        checkpoint_path=session.meta['checkpoint_path'],config_path=relative+'/config/eval_config.json')
    (output/'record.json').write_text(json.dumps(record,indent=2)+'\n')
    options = dict(options,output=str(output),client_video_dir=str(Path(options['client_video_dir'])/eval_id))
    return output, options


class EvalProcess:
    def __init__(self, session, options):
        if not session.begin_eval(): raise RuntimeError(session.notice if session.saved!='Saved' else 'Eval is not available')
        self.session, self.process, self.status, self.log, self.sock = session, None, {}, None, None
        child = None
        try:
            output, options = prepare_output(session,options)
            self.log=(output/'logs/eval.log').open('w')
            self.sock,child=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
            env=dict(os.environ,JAX_PLATFORMS=options.pop('platform'),XLA_PYTHON_CLIENT_PREALLOCATE='false')
            self.process=subprocess.Popen([sys.executable,'-m','expo_ft.eval.worker','--control-fd',str(child.fileno()),
                '--base-fd',str(session.base.fd),'--weights-fd',str(session.payload.fd)],
                env=env,pass_fds=(child.fileno(),session.base.fd,session.payload.fd),stdin=subprocess.DEVNULL,
                stdout=self.log,stderr=subprocess.STDOUT)
            send_packet(self.sock,options)
            # Keep draining status if the worker is busy and its command queue fills.
            self.sock.setblocking(False)
        except BaseException:
            if self.process is not None:
                self.process.terminate();self.process.wait()
            self.close();raise
        finally:
            if child is not None: child.close()

    def command(self, command, **kwargs):
        if self.process.poll() is not None:
            return False
        try:
            send_packet(self.sock, dict(command=command, **kwargs))
        except (OSError, EOFError):
            return False
        return True

    def poll(self):
        while select.select([self.sock],[],[],0)[0]:
            try: self.status,_=receive_packet(self.sock)
            except (ValueError,OSError): break
        code=self.process.poll()
        if code is None: return False
        error=self.status.get('error') or (f'Eval process exited with code {code}; see eval.log' if code else None)
        self.close()
        if error: self.session.notice=error
        return True

    def close(self):
        if self.log: self.log.close();self.log=None
        if self.sock: self.sock.close();self.sock=None
        self.session.end_eval()


class EvalControls:
    """Keyboard and socket controls share the session lock with the receiver."""
    def __init__(self, session, options):
        self.session, self.options = session, options
        self.launcher = ThreadPoolExecutor(max_workers=1, thread_name_prefix='eval-start')
        self.launch = self.worker = self.writer = self.episode_input = None
        self.pending_stop = False
        self.quit_requested = False

    def poll(self):
        if self.launch is not None and self.launch.done():
            try: self.worker = self.launch.result()
            except Exception as exc: self.session.notice = str(exc)
            self.launch = None
        if self.worker and self.worker.poll():
            self.worker = None
            self.pending_stop = False
        elif self.pending_stop:
            self.command('stop')

    def snapshot(self):
        state = self.session.snapshot()
        if state['meta']:
            # The checkpoint also contains config files, which aren't display data.
            state['meta'] = {k: state['meta'][k] for k in ('training_run_id', 'checkpoint_path', 'kind')}
        result = dict(state, episodes=self.options['episodes'], selected_robots=self.options['robots'],
                    launching=self.launch is not None, prompting=self.episode_input is not None,
                    worker=self.worker.status if self.worker else None)
        return deepcopy(result)

    def _idle(self):
        return (self.session.mode == 'receive' and self.worker is None and self.launch is None
                and self.episode_input is None
                and (self.session.saved == 'Saved' or not (self.writer and self.writer.is_alive())))

    def command(self, action, robot=None, episodes=None):
        """Return whether submitted. The worker rechecks robot state at execution."""
        if action in ('start', 'reset', 'discard', 'discard_active', 'undo'):
            if type(robot) is not int or robot not in (0, 1):
                raise ValueError('Expected robot 0 or 1')
            if robot not in self.options['robots']: return False
        elif robot is not None:
            raise ValueError(f'{action} does not take a robot')
        if action == 'begin':
            if type(episodes) is not int or episodes < 1:
                raise ValueError('Enter a positive episode count')
        elif episodes is not None:
            raise ValueError(f'{action} does not take an episode count')

        if self.quit_requested: return False
        if action in ('arm', 'disarm', 'save', 'begin', 'quit'):
            s = self.session
            with s.lock:
                if not self._idle(): return False
                if action == 'quit':
                    s.receive_armed = False
                    self.quit_requested = True
                    return True
                if action in ('arm', 'disarm'):
                    return s.receive_armed == (action == 'arm') or s.toggle_receive()
                if s.payload is None or (action == 'begin' and s.saved != 'Saved'): return False
                s.receive_armed = False
                if action == 'save':
                    if s.saved == 'Saved':
                        return s.persist()
                    self.writer = threading.Thread(target=s.persist)
                    self.writer.start()
                elif action == 'begin':
                    self.options = dict(self.options, episodes=episodes)
                    self.launch = self.launcher.submit(EvalProcess, s, dict(self.options))
                return True

        if action not in ('start', 'start_all', 'reset', 'discard', 'discard_active', 'undo', 'stop'):
            raise ValueError(f'Unknown eval command: {action}')
        if not self.worker or (self.pending_stop and action != 'stop'): return False
        # Only the worker sees live robot state. Its last published status
        # may already be stale when a key or a dashboard command arrives.
        if action == 'start':
            sent = self.worker.command('start', robots=[robot])
        elif action == 'start_all':
            sent = self.worker.command('start', robots=self.options['robots'])
        elif action in ('discard', 'discard_active', 'undo', 'reset'):
            sent = self.worker.command(action, robot=robot)
        elif action == 'stop':
            sent = self.worker.command('stop')
            if sent and self.pending_stop:
                self.session.notice = 'Stop sent to eval worker'
                self.pending_stop = False
        if not sent:
            self.session.notice = f'Could not send {action} to eval worker'
        return sent

    def handle_key(self, key):
        """Return False to exit the receiver."""
        s = self.session
        if self.episode_input is not None:
            if not key or key == b'\x03': return False
            if key == b'\x1b':
                self.episode_input = None
                s.notice = 'Eval cancelled'
            elif key in (b'\r', b'\n'):
                episodes = int(self.episode_input) if self.episode_input else self.options['episodes']
                if episodes < 1:
                    s.notice = 'Enter a positive episode count'
                else:
                    self.episode_input = None
                    self.command('begin', episodes=episodes)
            elif key in (b'\x7f', b'\x08'):
                self.episode_input = self.episode_input[:-1]
            elif b'0' <= key <= b'9' and len(self.episode_input) < 9:
                self.episode_input += key.decode('ascii')
        elif self.worker:
            if key in (b'\x1b', b'q', b'\x03'):
                self.pending_stop = not self.command('stop')
                if self.pending_stop:
                    s.notice = 'Waiting to send stop to eval worker'
            elif key.lower() in (b'd', b'f'): self.command('discard', {b'd': 0, b'f': 1}[key.lower()])
            elif key in (b'r', b't'): self.command('reset', {b'r': 0, b't': 1}[key])
            elif key == b' ': self.command('start_all')
            elif key in (b'0', b'1'): self.command('start', int(key))
        elif key in (b'q', b'\x03', b''): return False
        elif key in (b'r', b'R'):
            with s.lock:
                self.command('disarm' if s.receive_armed else 'arm')
        elif key in (b's', b'S'): self.command('save')
        elif key in (b'e', b'E'):
            with s.lock:
                if self._idle() and s.saved == 'Saved':
                    s.receive_armed = False
                    s.notice = 'Choose episodes per robot'
                    self.episode_input = ''
                elif s.mode == 'receive':
                    s.notice = 'Save checkpoint with S before starting eval'
        return True

    def close(self):
        if self.launch is not None:
            try: self.worker = self.launch.result()
            except Exception: pass
        self.launcher.shutdown(wait=True)
        if self.worker:
            sent = self.worker.command('stop')
            while not self.worker.poll():
                if not sent:
                    sent = self.worker.command('stop')
                time.sleep(.1)
        if self.writer: self.writer.join()


def lines(session, worker, episodes):
    s=session.snapshot();m=s['meta']
    result=[f"Remote Checkpoint Eval   |   {'EVAL' if worker else 'RECEIVE / SAVE'}",'']
    if m:
        result += [f"Run     {m['training_run_id']}",f"Checkpoint {m['checkpoint_path']}    Policy {m['kind']}",
                   f"Storage {s['saved']}",f"Path    {s['saved_path'] or location(session.root,m)/WEIGHTS_NAME}"]
    else: result += ['Checkpoint   None']
    reception = ('Transferring; further offers blocked' if s['mode']=='receiving' else
                 'Blocked during '+s['mode'] if s['mode']!='receive' else
                 'Ready for ONE transfer' if s['receive_armed'] else 'Locked')
    result += [f'Reception {reception}']
    result += ['',s['notice']]
    progress=s['progress']
    if s['mode']=='receiving' and progress and progress['size']:
        result += [f"Received {progress['done']/1e9:.2f} / {progress['size']/1e9:.2f} GB"]
    if worker:
        status=worker.status
        result += [status.get('phase','Loading model'), 'New checkpoint reception disabled',
                   f'Target: {episodes} episodes per robot | Success / completed (%)', '']
        for r,state in status.get('robots',{}).items():
            last='—' if state['last'] is None else 'SUCCESS' if state['last'] else 'FAIL'
            rate=f"{100*state['successes']/state['episodes']:.1f}%" if state['episodes'] else '—'
            result.append(f"Robot {r}  {state['status']:<18}  {state['steps']:3}/{status['max_steps']} steps"
                          f"   {state['successes']}/{state['episodes']} ({rate})   last {last}")
            result.append('       ' + format_rollout_metrics(state))
            if state.get('notice'): result.append('       ' + state['notice'])
        result += ['','[0/1] Start robot  [Space] Start READY robots  [r/t] Reset READY/BLOCKED robot 0/1',
                   '[D/F] Discard active / undo last READY episode, robot 0/1  [Esc] End eval']
    else:
        gpu = 'Starting eval' if s['mode']=='eval' else 'GPU released'
        action = 'Eval' if s['mode']=='receive' and s['saved']=='Saved' else 'Eval (disabled)'
        receive_action = ('Receive (disabled)' if s['mode']!='receive' else
                          'Lock reception' if s['receive_armed'] else 'Allow one receive')
        result += ['',f"State   {s['mode']}    {gpu}",f'[E] {action}  [S] Save  [R] {receive_action}  [Q] Quit']
    return result


def run_controls(controls):
    from eval_sft_robots import keyboard
    session = controls.session
    with keyboard() if sys.stdin.isatty() else nullcontext() as fd:
        while True:
            with session.lock:
                if controls.quit_requested: return
                controls.poll()
                if fd is not None:
                    episodes = controls.options['episodes']
                    display = lines(session, controls.worker, episodes)
                    if controls.episode_input is not None:
                        display += ['', f'Episodes per robot [{episodes}]: {controls.episode_input}',
                                    '[Enter] Confirm  [Backspace] Edit  [Esc] Cancel']
            if fd is None:
                time.sleep(.1)
                continue
            sys.stdout.write('\033[H\033[J'+'\n'.join(display)+'\n')
            sys.stdout.flush()
            if select.select([fd], [], [], .1)[0]:
                key = os.read(fd, 1)
                with session.lock:
                    if controls.quit_requested or not controls.handle_key(key):
                        break


def main():
    os.environ['JAX_PLATFORMS']='cpu'  # Parent never creates a GPU context.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dashboard-socket', help='Optional private Unix socket for eval controls')
    p.add_argument('--mailbox',required=True)
    p.add_argument('--base-params',type=Path,required=True)
    p.add_argument('--experiments-root',type=Path,default=Path('/iliad/u/kevinon/experiments/expo-ft'))
    p.add_argument('--weights',type=Path,help='Saved trainable_weights.bin or checkpoint directory (legacy eval/weights.bin accepted)')
    p.add_argument('--robots',type=int,nargs='+',choices=[0,1],default=[0,1])
    p.add_argument('--episodes',type=int,default=30,help='Default for the episode-count prompt shown before each eval')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--base-port',type=int,default=8202)
    p.add_argument('--task',default='configs/task/pick.py')
    p.add_argument('--robot-config-dir',default='configs/robots')
    p.add_argument('--client-video-dir',required=True)
    p.add_argument('--platform',default='cuda',choices=['cuda','cpu'])
    a=p.parse_args()
    if not sys.stdin.isatty() and not a.dashboard_socket: p.error('Interactive terminal or --dashboard-socket required')
    if a.episodes<1 or len(set(a.robots))!=len(a.robots): p.error('Positive episodes and distinct robots required')
    if not Path(a.client_video_dir).is_absolute(): p.error('client-video-dir must be an absolute WS path')
    options={k:getattr(a,k) for k in ('robots','episodes','seed','host','base_port','task','robot_config_dir','client_video_dir','platform')}
    print('Loading local base into CPU RAM...',flush=True)
    base=load_base(a.base_params)
    session=Session(base,a.experiments_root)
    if a.weights:
        session.load_saved(a.weights)
    channel=Channel(a.mailbox)
    stop=threading.Event();thread=threading.Thread(target=receiver,args=(channel,session,stop),daemon=True)
    thread.start()
    controls = EvalControls(session, options)
    try:
        with serve(a.dashboard_socket, partial(control_request, controls), lock=session.lock):
            run_controls(controls)
    finally:
        controls.close()
        stop.set();thread.join()
        channel.close();session.close();base.close()


if __name__=='__main__':main()
