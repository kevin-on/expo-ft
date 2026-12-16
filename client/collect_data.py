import os
import shutil
import select
import termios
import time
import tty
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import cv2
import h5py
import imageio
import numpy as np
from absl import app, flags
from ml_collections import config_flags
from droid.misc.time import time_ms

from client.real_utils.config import apply_robot_config, check_cameras
from client.real_utils.vertical_control import vertical_orientation, vertical_velocity_action
from droid.trajectory_utils.trajectory_writer import write_dict_to_hdf5

FLAGS = flags.FLAGS

flags.DEFINE_string(
    "save_root",
    "data/pick_and_place_cube",
    "Root directory where collected trajectories will be stored.",
)
flags.DEFINE_integer(
    "num_episodes",
    0,
    "Number of successful trajectories to collect. Set to 0 to run indefinitely.",
)
config_flags.DEFINE_config_file(
    "task_config",
    "configs/task/pick.py",
    "File path to the task configuration.",
    lock_config=False,
)
flags.DEFINE_string(
    "robot_config",
    None,
    "Robot JSON overriding the task's server, camera, and SpaceMouse settings.",
)
flags.DEFINE_bool("launch_controllers", False, "With a robot profile, start controllers on a standalone DROID server.")
flags.DEFINE_alias("launch-controllers", "launch_controllers")
flags.DEFINE_bool(
    "save_right_images",
    True,
    "Save both physical eyes in HDF5 and MP4; otherwise save the configured eye only.",
)
flags.DEFINE_bool(
    "keep_vertical",
    False,
    "After each reset, actively keep tool +Z toward base -Z using the post-reset yaw; ignore mouse rotation.",
)
flags.DEFINE_alias("keep-vertical", "keep_vertical")
flags.DEFINE_bool(
    "test_detector",
    False,
    "Run without saving and keep checking after detector completion; D or 2 resets.",
)
# Saved MP4 encoder CPU budget (per writer).
flags.DEFINE_integer("video_encoder_threads", 2, "CPU encoding threads per MP4 writer.")
flags.DEFINE_alias("video-encoder-threads", "video_encoder_threads")
# Saved MP4 resolution (width, height); reuse resized HDF5 images.
flags.DEFINE_integer("video_save_width", 320, "Width of saved MP4 frames.")
flags.DEFINE_integer("video_save_height", 180, "Height of saved MP4 frames.")


class CollectionKeys:
    """Single owner of collection terminal input; preserve Ctrl+C and restore tty."""

    def __enter__(self):
        self.fd = None
        self.saved = None
        self.escape = None
        try:
            self.fd = os.open('/dev/tty', os.O_RDONLY | os.O_NONBLOCK)
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd, termios.TCSANOW)
        except (OSError, termios.error):
            self.__exit__(None, None, None)
            print('[collection] No controlling terminal; discard hotkey unavailable.')
        else:
            print('[collection] D: discard current rollout and reset | 1: success | 2: discard/reset | Ctrl+C: exit (no Enter needed)')
        return self

    def __exit__(self, *_):
        if self.fd is not None:
            try:
                if self.saved is not None:
                    termios.tcsetattr(self.fd, termios.TCSANOW, self.saved)
            finally:
                os.close(self.fd)
                self.fd = None

    def clear(self):
        self.escape = None
        if self.fd is not None:
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def poll(self):
        if self.fd is None or not select.select([self.fd], [], [], 0)[0]:
            return None
        try:
            keys = os.read(self.fd, 4096).lower()
        except BlockingIOError:
            return None
        plain = bytearray()
        for key in keys:
            if self.escape == 'start':
                self.escape = 'sequence' if key in (ord('['), ord('o')) else None
            elif self.escape == 'sequence':
                if 0x40 <= key <= 0x7e:
                    self.escape = None
            elif key == 27:
                self.escape = 'start'
            else:
                plain.append(key)
        # Ignore arrow/function escape sequences (Left ends in D!). Discard
        # takes precedence over success, even when both arrive in one read.
        if b'd' in plain or b'2' in plain:
            return 'discard'
        if b'1' in plain:
            return 'success'
        return None  # Enter / 3 / unrelated keys never enter a blocking prompt.


def collection_observation(env, raw_obs, save_right_images):
    """Physical camera eyes and robot coordinates; model reflection is deferred."""
    saved_obs = env.transform_observation(raw_obs)
    for camera_id, prefix in (
        (env.side_camera_id, "exterior_image_1"),
        (env.wrist_camera_id, "wrist_image"),
    ):
        serial, selected_eye = camera_id.rsplit("_", 1)
        if selected_eye not in ("left", "right"):
            raise ValueError(f"Unsupported camera eye: {selected_eye}")
        selected_image = saved_obs.pop(f"{prefix}_left")
        eyes = ("left", "right") if save_right_images else (selected_eye,)
        for eye in eyes:
            saved_obs[f"{prefix}_{eye}"] = (
                selected_image if eye == selected_eye else
                env.observation_image(raw_obs, f"{serial}_{eye}")
            )
    # Retain the model/schema alias; it is never a third physical camera.
    saved_obs["exterior_image_2_left"] = saved_obs.get(
        "exterior_image_1_left", saved_obs["exterior_image_2_left"]
    )
    return saved_obs


class CollectionRecorder:
    """One ordered worker writes paired HDF5 rows and MP4s for an episode."""

    def __init__(self, env, episode_dir, save_right_images,
                 video_size, max_pending=8, video_encoder_threads=2):
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.env = env
        self.filepath = os.path.join(episode_dir, "traj.hdf5")
        self.video_dir = os.path.join(episode_dir, "recordings", "MP4")
        self.save_right_images = save_right_images
        if video_encoder_threads < 1:
            raise ValueError("video_encoder_threads must be positive")
        self.video_encoder_threads = video_encoder_threads
        self.video_size = video_size
        self.max_pending = max_pending
        self.pending = deque()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="collect-recorder")
        self.hdf5 = None
        self.videos = {}
        self.error = None

    def check(self):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()

    def submit(self, obs, action):
        self.check()
        if len(self.pending) >= self.max_pending:
            # Backpressure instead of dropping paired samples or growing RAM forever.
            print("[recording] queue full; waiting for storage worker")
            self.pending[0].result()
            self.pending.popleft()
        # DROID publishes new image arrays for each snapshot. Freeze mutable state and actions only.
        obs = {key: value if key in ("image", "prepared_images") else deepcopy(value)
               for key, value in obs.items()}
        self.pending.append(self.executor.submit(self._write, obs, deepcopy(action)))

    def _write(self, obs, action):
        if self.error is not None:
            raise self.error
        try:
            saved_obs = collection_observation(self.env, obs, self.save_right_images)
            if self.hdf5 is None:
                self.hdf5 = h5py.File(self.filepath, "x")
                os.makedirs(self.video_dir, exist_ok=True)
                for key, val in saved_obs.items():
                    if key == "exterior_image_2_left":
                        continue  # Keep the HDF5 alias, omit its duplicate video.
                    if isinstance(val, np.ndarray) and val.ndim == 3 and val.shape[-1] == 3:
                        self.videos[key] = imageio.get_writer(
                            os.path.join(self.video_dir, f"{key}.mp4"),
                            fps=self.env.control_hz, format="ffmpeg", codec="libx264", macro_block_size=1,
                            output_params=["-preset", "ultrafast", "-crf", "28",
                                           "-threads", str(self.video_encoder_threads)],
                        )
            # Use the existing HDF5 schema/serializer, synchronously in this worker.
            # No second unbounded writer queue; write failures reach the control loop.
            write_dict_to_hdf5(self.hdf5, {"saved_observation": saved_obs, "action": action})
            for key, writer in self.videos.items():
                frame = np.asarray(saved_obs[key], dtype=np.uint8)
                if (frame.shape[1], frame.shape[0]) != self.video_size:
                    frame = cv2.resize(frame, self.video_size, interpolation=cv2.INTER_LINEAR)
                writer.append_data(frame)
        except BaseException as exc:
            self.error = exc
            raise

    def _close(self, metadata):
        error = self.error
        try:
            if self.hdf5 is not None:
                for key, value in metadata.items():
                    self.hdf5.attrs[key] = value
        except BaseException as exc:
            error = error or exc
        finally:
            for writer in self.videos.values():
                try:
                    writer.close()
                except BaseException as exc:
                    error = error or exc
            if self.hdf5 is not None:
                try:
                    self.hdf5.close()
                except BaseException as exc:
                    error = error or exc
        if error is not None:
            raise error

    def close(self, metadata):
        try:
            # FIFO executor: every accepted sample finishes before files close/reset.
            self.executor.submit(self._close, deepcopy(metadata)).result()
        finally:
            self.executor.shutdown(wait=True)
            self.pending.clear()


def smallest_missing_id(dir_path: str) -> int:
    os.makedirs(dir_path, exist_ok=True)
    ids = set()
    for name in os.listdir(dir_path):
        p = os.path.join(dir_path, name)
        if os.path.isdir(p) and name.isdigit():
            ids.add(int(name))
    i = 0
    while i in ids:
        i += 1
    return i


def collect_trajectory(
    env,
    controller,
    episode_dir=None,
    *,
    test_detector=False,
    keep_vertical=False,
    keys=None,
    save_right_images=True,
    video_size=(320, 180),
    video_encoder_threads=2,
):
    controller.reset_state()
    env.camera_reader.set_trajectory_mode()

    recorder = None

    t_reset0 = time.perf_counter()
    env.reset()
    if keys is not None:
        keys.clear()  # Ignore commands typed during reset / previous file finalization.
    print("[between-episode] env.reset()={:.2f}s (start of episode)".format(time.perf_counter() - t_reset0))
    vertical_target = None  # Re-anchor yaw from this episode's post-reset observation.

    start_recording = False
    last_control_start = None
    recorded_steps = 0
    first_recorded_step_time = None
    last_recorded_step_time = None

    try:
        while True:
            manual = keys.poll() if keys is not None else None
            if manual == 'discard':
                return {'success': False, 'failure': False, 'discarded': True}
            if recorder is not None:
                recorder.check()
            time_start = time_ms()
            controller_info = controller.get_info()
            control_timestamps = {"step_start": time_ms()}
            t_after_controller = time_ms()

            read_camera_start = time_ms()
            obs = env.get_raw_observation()
            read_camera_end = time_ms()
            if keys is not None:
                latest = keys.poll()
                if latest == 'discard':
                    return {'success': False, 'failure': False, 'discarded': True}
                manual = latest or manual
                # Collection owns tty input. Do not let the normal manual detector
                # race this reader or block on readline while tty is in cbreak mode.
                done, success, _, _ = env.get_info_for_step(obs, manual_override=manual or 'keep_going')
            else:
                done, success, _, _ = env.get_info_for_step(obs)
            t_after_obs = time_ms()

            # Return as soon as done is detected -- don't compute/send one more action
            # (e.g. a gripper release) to the robot after the episode is already over.
            if done:
                if test_detector:
                    print(f"Done (success={success}); test_detector=True")
                    continue
                result = {
                    "success": success,
                    "failure": not success,
                    "info": controller_info,
                }
                return result

            obs["controller_info"] = controller_info

            control_timestamps["policy_start"] = time_ms()
            action, controller_action_info = controller.forward(obs, include_info=True)
            if keep_vertical:
                orientation = obs["robot_state"]["cartesian_position"][3:6]
                if vertical_target is None:
                    vertical_target = vertical_orientation(orientation)
                    print(f"[keep-vertical] target RPY [rad]: {vertical_target.tolist()}")
                action = vertical_velocity_action(action, orientation, vertical_target)

            control_timestamps["sleep_start"] = time_ms()
            if last_control_start is None:
                sleep_left = 0.0
            else:
                comp_time = time_ms() - last_control_start
                sleep_left = (1 / env.control_hz) - (comp_time / 1000)

            if sleep_left > 0:
                time.sleep(sleep_left)

            control_timestamps["control_start"] = time_ms()
            # Monotonic action-start time for the observation/action row we may save.
            recorded_step_time = time.perf_counter()
            action_info = env.step(action)
            last_control_start = control_timestamps["control_start"]

            control_timestamps["step_end"] = time_ms()
            action_info = dict(controller_action_info, **action_info)

            obs["timestamp"]["control"] = control_timestamps

            # Before the write below, so the step that opens the writers is itself saved.
            if not start_recording and controller_info["movement_enabled"] and episode_dir is not None:
                # SVO recording intentionally disabled: the MP4 writers below already
                # capture everything we need, and enabling SVO makes each control-loop
                # grab() also H.265-encode+write the full frame inline (~10-14ms added
                # to read_camera). We keep only the MP4 stream.
                start_recording = True
                recorder = CollectionRecorder(
                    env, episode_dir, save_right_images, video_size,
                    video_encoder_threads=video_encoder_threads,
                )
                print("start recording (async HDF5 + MP4)")

            if recorder is not None and start_recording:
                recorder.submit(obs, action_info)
                recorded_steps += 1
                if first_recorded_step_time is None:
                    first_recorded_step_time = recorded_step_time
                last_recorded_step_time = recorded_step_time

            t_after_timestep = time_ms()

            time_end = time_ms()
            # Block timings (ms)
            ts = control_timestamps
            print(
                "timing ms:",
                "controller=", t_after_controller - time_start,
                "read_camera=", read_camera_end - read_camera_start,
                "get_info=", t_after_obs - read_camera_end,
                "policy=", ts["sleep_start"] - ts["policy_start"],
                "sleep=", ts["control_start"] - ts["sleep_start"],
                "env_step=", ts["step_end"] - ts["control_start"],
                "record_enqueue=", t_after_timestep - ts["step_end"],
                "timestep_append=", time_end - t_after_timestep,
                "| total=", time_end - time_start,
            )
    finally:
        # N recorded steps span N-1 intervals; exclude reset, idle before recording,
        # the terminal unsaved step, and file finalization from this measurement.
        recorded_duration_s = (
            last_recorded_step_time - first_recorded_step_time if recorded_steps > 1 else 0.0
        )
        recorded_fps = (
            (recorded_steps - 1) / recorded_duration_s if recorded_duration_s > 0 else float("nan")
        )
        timing_metadata = {
            "keep_vertical": keep_vertical,
            "recorded_steps": recorded_steps,
            "recorded_duration_s": recorded_duration_s,
            "recorded_fps": recorded_fps,
        }
        print(
            f"[episode-recording] steps={recorded_steps} "
            f"first_to_last_s={recorded_duration_s:.3f} avg_hz={recorded_fps:.3f}"
        )
        t0 = time.perf_counter()
        if recorder is not None:
            metadata = dict(controller_info) if "controller_info" in locals() else {}
            metadata.update(timing_metadata)
            metadata.update(
                side_camera_id=env.side_camera_id,
                wrist_camera_id=env.wrist_camera_id,
                save_right_images=save_right_images,
                image_keys_are_physical=True,
            )
            recorder.close(metadata)
        print("[between-episode] drain_and_close_recording={:.2f}s".format(time.perf_counter() - t0))

def run_and_route_one(env, controller, base_dir, *, keys=None, keep_vertical=False,
                      save_right_images=True, video_size=(320, 180), video_encoder_threads=2):
    tmp_root = os.path.join(base_dir, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    # A fast discard/retry must never reuse another attempt's partial directory.
    tmp_dir = tempfile.mkdtemp(prefix="session_", dir=tmp_root)
    print("Temp session dir:", tmp_dir)
    result = collect_trajectory(
        env, controller, episode_dir=tmp_dir, keys=keys, keep_vertical=keep_vertical,
        save_right_images=save_right_images, video_size=video_size,
        video_encoder_threads=video_encoder_threads,
    )

    if not result["success"]:
        # collect_trajectory drains and closes every writer before deletion/reset.
        shutil.rmtree(tmp_dir)
        print("Discarded current rollout (HDF5 + MP4). Resetting for a new attempt.")
        return {"dest_dir": None, "id": None, "result": result}

    outcome_root = os.path.join(base_dir, "success")
    new_id = smallest_missing_id(outcome_root)
    dest_dir = os.path.join(outcome_root, str(new_id))
    t_move0 = time.perf_counter()
    shutil.move(tmp_dir, dest_dir)
    print("[between-episode] move={:.2f}s".format(time.perf_counter() - t_move0))
    print("Result saved:", os.path.join(dest_dir, "traj.hdf5"),
          os.path.join(dest_dir, "recordings", "MP4"))
    return {"dest_dir": dest_dir, "id": new_id, "result": result}


def main(_):
    from client.real_utils.spacemouse import spacemouse_policy

    if FLAGS.video_encoder_threads < 1:
        raise ValueError("video_encoder_threads must be positive")
    width, height = FLAGS.video_save_width, FLAGS.video_save_height
    if width <= 0 or height <= 0:
        raise ValueError("video_save_width/height must both be positive")
    task_config = apply_robot_config(FLAGS.task_config, FLAGS.robot_config)

    base_dir = FLAGS.save_root
    os.makedirs(base_dir, exist_ok=True)

    # use cartesian velocity and velocity for collecting data
    task_config.action_space = "cartesian_velocity"
    task_config.gripper_action_space = "velocity"
    
    env_kwargs = dict(task_config)
    env_kwargs["read_all_camera_eyes"] = FLAGS.save_right_images
    if task_config.get("record_camera"):
        env_kwargs["video_dir"] = os.path.join(base_dir, "recordings")
    env_kwargs.setdefault("release_unused_cameras", False)
    if FLAGS.robot_config:
        env_kwargs["launch_controller"] = FLAGS.launch_controllers
        check_cameras(env_kwargs)
    controller = spacemouse_policy(task_config)
    env = task_config.env(**env_kwargs)
    # Teleop collection ends episodes on success/detector/manual/bounds only, not the step budget.
    env.ignore_auto_reset = True

    try:
        with CollectionKeys() as keys:
            run_collection(
                env, controller, base_dir, keys=keys, num_episodes=FLAGS.num_episodes,
                test_detector=FLAGS.test_detector, keep_vertical=FLAGS.keep_vertical,
                save_right_images=FLAGS.save_right_images, video_size=(width, height),
                video_encoder_threads=FLAGS.video_encoder_threads,
            )
    finally:
        env.close()


def run_collection(env, controller, base_dir, *, keys=None, num_episodes=0,
                   test_detector=False, keep_vertical=False, save_right_images=True,
                   video_size=(320, 180), video_encoder_threads=2):
    if test_detector:
        print("test_detector=True: no saving. D/2 resets; Ctrl+C stops.")
        while True:
            collect_trajectory(env, controller, test_detector=True,
                               keep_vertical=keep_vertical, keys=keys)

    attempts = 0
    successful_episodes = 0
    while num_episodes <= 0 or successful_episodes < num_episodes:
        attempts += 1
        print(f"Starting trajectory #{attempts} (Successful: {successful_episodes}/{num_episodes or '∞'})")
        routed = run_and_route_one(
            env, controller, base_dir, keys=keys, keep_vertical=keep_vertical,
            save_right_images=save_right_images, video_size=video_size,
            video_encoder_threads=video_encoder_threads,
        )
        if routed["result"]["success"]:
            successful_episodes += 1
            print(f"Completed successful trajectory #{successful_episodes} (Attempts: {attempts})")


if __name__ == "__main__":
    app.run(main)
