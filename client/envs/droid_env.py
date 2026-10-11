import time
from functools import partial
import logging
from pathlib import Path

import cv2
import numpy as np

from droid.robot_env import RobotEnv
from client.envs.utils import process_image_for_obs
from client.envs.camera_config import selected_views, prepare_images
from client.envs.zed_recorder import ZedRecorder, release_unused_zeds, release_zed_from_reader
from client.real_utils.vis_utils import save_episode_video as save_episode_video_to_disk
from client.real_utils.async_video import EpisodeVideoWriter
from client.real_utils.detector import PickBlocksDetector
from client.real_utils.detector import LightPlugDetector
from client.real_utils.detector import success_detector_manual


def _prepare_video_frame(prefix, frame):
    """Convert one owned camera image without resizing, cropping or joining views."""
    if prefix in ("side", "wrist"):
        return process_image_for_obs(frame, bgr_to_rgb=True, image_size=None)
    rec = np.asarray(frame, dtype=np.uint8)
    return cv2.cvtColor(rec, cv2.COLOR_BGRA2RGB if rec.shape[-1] == 4 else cv2.COLOR_BGR2RGB)


class DroidEnv(RobotEnv):
    def __init__(
        self,
        action_space = "joint_velocity",
        gripper_action_space = "position",
        auto_reset_steps = 0,
        ignore_auto_reset = False,
        bounds = None,
        reset_joints = None,
        reset_joint_tolerance_rad = 0.1,
        reset_random = False,
        randomize_low = None,
        randomize_high = None,
        image_size = None,
        action_keys = None,
        side_camera_id = None,
        wrist_camera_id = None,
        language_instruction = None,
        control_hz = None,
        video_dir = None,
        async_video = False,
        video_encoder_threads = 2,
        camera_crops = None,
        camera_buffer = None,
        camera_intrinsics = None,
        camera_extrinsics = None,
        record_camera = None,
        **kwargs,
    ):
        if video_encoder_threads < 1:
            raise ValueError("video_encoder_threads must be positive")
        self.reset_joint_tolerance_rad = float(reset_joint_tolerance_rad)
        if not np.isfinite(self.reset_joint_tolerance_rad) or self.reset_joint_tolerance_rad <= 0:
            raise ValueError('reset_joint_tolerance_rad must be finite and positive')
        self.video_encoder_threads = video_encoder_threads
        robot_kwargs = {key: kwargs[key] for key in (
            "robot_server_ip", "robot_server_port", "launch_controller", "camera_serials",
            "wrist_camera_serial", "camera_kwargs", "blank_camera_serials",
        ) if key in kwargs}
        self.camera_crops = camera_crops or {}
        self.camera_resolutions = {}
        for camera_id, kind in ((side_camera_id, 'varied_camera'), (wrist_camera_id, 'hand_camera')):
            settings = kwargs.get('camera_kwargs', {}).get(kind, {})
            self.camera_resolutions[camera_id] = settings.get('capture_resolution', '1080p')
        # Collection explicitly requests both eyes; online/eval select only their inputs.
        if not kwargs.get('read_all_camera_eyes', False):
            robot_kwargs['camera_views'] = selected_views((side_camera_id, wrist_camera_id))
        if kwargs.get("blank_camera_serials"):
            if (image_size is None or len(image_size) != 2
                    or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in image_size)):
                raise ValueError("Blank cameras require image_size=(height, width) with positive integers")
            if record_camera in kwargs["blank_camera_serials"]:
                raise ValueError("record_camera must be a real camera, not a blank camera")
        super().__init__(
            action_space=action_space,
            gripper_action_space=gripper_action_space,
            reset_joints=reset_joints,
            randomize_low=randomize_low,
            randomize_high=randomize_high,
            **robot_kwargs,
        )
        self.camera_reader.set_trajectory_mode()
        
        self.bounds = bounds
        self.auto_reset_steps = auto_reset_steps
        self.ignore_auto_reset = ignore_auto_reset
        self._steps_since_reset = 0

        self.reset_random = reset_random
        self.image_size = image_size
        if self.blank_camera_serials:
            logging.getLogger(__name__).warning(
                "TEST MODE: using blank uint8 images for cameras %s", self.blank_camera_serials
            )
        self.side_camera_id = side_camera_id
        self.wrist_camera_id = wrist_camera_id
        self.record_camera = record_camera
        self.language_instruction = language_instruction
        self._camera_intrinsics = camera_intrinsics  # optional fallback for action viz (dict cam_id -> 3x3 K)
        self._camera_extrinsics = camera_extrinsics  # optional fallback (dict cam_id -> 6D pose)

        # for handling environment errors   
        self.done, self.success, self.reward, self.info = False, False, 0, {}
        self._last_gripper_velocity = 0.0
        self.prev_obs = None
        self.control_hz = control_hz
        self.video_dir = video_dir
        self._video_frames = {"side": [], "wrist": [], "record": []}
        self._ep_count = 0
        self._last_episode_video = None
        self._active_episode = False
        self._active_episode_video = None
        self._video_writer = (
            EpisodeVideoWriter(
                partial(save_episode_video_to_disk, fps=self.control_hz,
                        encoder_threads=self.video_encoder_threads),
                _prepare_video_frame,
            ) if async_video and video_dir else None
        )

        self.camera_buffer = dict(camera_buffer or {})
        if self.camera_buffer.get('enabled', False):
            rates = [v.get('camera_fps', 15) for v in kwargs.get('camera_kwargs', {}).values()]
            self.camera_reader.configure_buffer(
                self._prepare_camera_images, fps=min(rates or [15]),
                max_age_ms=self.camera_buffer.get('max_age_ms', 250),
                timeout=self.camera_buffer.get('timeout_seconds', 10))

    def _prepare_camera_images(self, data):
        # Camera worker reads static calibration only, never robot state or episode state.
        intrinsics = {}
        for camera in self.camera_reader.camera_dict.values():
            intrinsics.update({key: value['cameraMatrix'] for key, value in camera.get_intrinsics().items()})
        raw = dict(data, camera_intrinsics=intrinsics)
        ids = [key for key in (self.side_camera_id, self.wrist_camera_id) if key in data.get('image', {})]
        images, intrinsics = prepare_images(raw, ids, self.camera_crops, self.camera_resolutions, self.image_size)
        return dict(data, prepared_images=images, prepared_intrinsics=intrinsics)

    def reset(self, *, return_observation=True, allow_success_drop=True):
        # A normal reset accepts the preceding result; completed-episode undo
        # remains separate. A cancelled attempt must be discarded before reset.
        self._active_episode = False
        self._active_episode_video = None
        if not allow_success_drop:
            # Stop/drain resets must consume the previous result without dropping.
            self.done, self.success = False, False
        self._before_reset()
        self.done, self.success, self.reward, self.info = False, False, 0, {}
        self._steps_since_reset = 0
        self._video_frames = {"side": [], "wrist": [], "record": []}
        super().reset(randomize=self.reset_random)
        if self.camera_buffer.get('enabled', False):
            self.camera_reader.require_fresh(time.time_ns()/1e6)
        # Deferred rollout reads its first camera frame only after learner updates.
        observation = self.get_observation() if return_observation else None
        if getattr(self, '_deferred_reset_guard', False):
            # Deferred RPCs perform the authoritative fresh-joint check and
            # return a robot-local blocked result if telemetry is unavailable.
            return observation
        logger = logging.getLogger(__name__)
        try:
            actual = np.asarray(self.prev_obs["robot_state"]["joint_positions"]
                                if return_observation else self._robot.get_joint_positions())
            if not self.reset_random:
                target = np.asarray(self.reset_joints)
                error = actual - target
                max_abs_error = float(np.max(np.abs(error)))
                if max_abs_error >= 0.1:
                    logger.warning(
                        "RESET_CHECK target_rad=%s actual_rad=%s error_rad=%s max_abs_error_rad=%.6f",
                        target.tolist(), actual.tolist(), error.tolist(), max_abs_error,
                    )
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("RESET_CHECK joint comparison unavailable: %s", exc)
        return observation

    def _before_reset(self):
        """Override in subclasses to e.g. reset detector sequence and move_up before reset."""
        pass

    def begin_episode(self):
        """Own only the deferred attempt whose start guard just passed."""
        if self._active_episode:
            raise RuntimeError('Episode already started; reset before starting again')
        self._active_episode = True
        self._active_episode_video = None

    def get_info_for_step(self, raw_obs=None, *, manual_override=None):
        if (getattr(self, '_active_episode', False)
                and self._active_episode_video is not None):
            # A repeated terminal poll must not save/count this attempt twice.
            return self.done, self.success, self.reward, 0.0
        if raw_obs is None:
            raw_obs = self.prev_obs
        time_stop = self.auto_reset_due()
        reached_boundary = self.reached_boundary(raw_obs)

        manual = success_detector_manual() if manual_override is None else manual_override
        if manual == "success":
            done, success, manual_stop = True, True, True
        elif manual == "reset":
            done, success, manual_stop = True, False, True
        else:
            manual_stop = False
            success, terminate = self.detect(raw_obs)
            if terminate: print(f"Terminate: {terminate}")
            done = bool(success or terminate or time_stop)

        if done:
            print(f"Done! Success: {success}, Time stop: {time_stop}, Manual stop: {manual_stop}, Reached boundary: {reached_boundary}")
            videos = [(view, frames) for view, frames in self._video_frames.items()
                      if self.video_dir and frames]
            self._video_frames = {"side": [], "wrist": [], "record": []}
            pending, paths = None, []
            if videos:
                if self._video_writer is not None:
                    # Transfer the old lists, not copies or buffers reused by reset.
                    # Terminal RPC can return while the worker encodes the episode.
                    pending = self._video_writer.submit(videos, self.video_dir, self._ep_count)
                else:
                    for prefix, frames in videos:
                        path = save_episode_video_to_disk(frames, self.video_dir, self._ep_count, prefix=prefix,
                                                          fps=self.control_hz,
                                                          encoder_threads=self.video_encoder_threads)
                        if path is not None:
                            paths.append(path)
            self._last_episode_video = (pending, paths)
            if getattr(self, '_active_episode', False):
                self._active_episode_video = self._last_episode_video
            if self.video_dir:
                self._ep_count += 1
        self.done, self.success, self.reward, self.info = done, success, 1.0 if success else 0.0, {}
        reward = 1.0 if success else 0.0
        mask = 0.0 if done else 1.0
        return done, success, reward, mask

    def discard_episode(self):
        """Discard this active attempt, including a terminal save racing cancellation.

        No reset, robot command, or camera read runs here. The RPC caller owns
        the following reset. Wait for its encoder before deleting owned files.
        """
        if not self._active_episode:
            return False
        if getattr(self, '_recorder', None) is not None:
            raise RuntimeError('Active episode discard does not support a separate record_camera')
        self.done, self.success, self.reward, self.info = False, False, 0, {}
        self._video_frames = {"side": [], "wrist": [], "record": []}
        video = self._active_episode_video
        if video is not None:
            pending, paths = video
            if pending is not None:
                paths = pending.result()
            for path in paths:
                Path(path).unlink(missing_ok=True)
            if self._last_episode_video is video:
                self._last_episode_video = None
            if self.video_dir:
                self._ep_count -= 1
        self._active_episode = False
        self._active_episode_video = None
        return True

    def discard_last_episode(self):
        """Delete only the latest completed attempt's owned files, once saved."""
        if self._last_episode_video is None:
            return False
        # A separately recorded HQ clip has its own lifecycle; do not silently
        # claim deletion of a clip we do not own here.
        if getattr(self, '_recorder', None) is not None:
            raise RuntimeError('Episode discard does not support a separate record_camera')
        video = self._last_episode_video
        pending, paths = video
        if pending is not None:
            if not pending.done():
                return False
            paths = pending.result()
        for path in paths:
            Path(path).unlink(missing_ok=True)
        self._last_episode_video = None
        if getattr(self, '_active_episode_video', None) is video:
            self._active_episode_video = None
            self._active_episode = False
        if self.video_dir:
            self._ep_count -= 1
        return True

    def detect(self, raw_obs):
        """Override in subclasses. Base: no detector, always False."""
        raise NotImplementedError("detect not implemented for base DroidEnv")

    def get_state(self):
        started = time.perf_counter()
        result = super().get_state()
        self._state_read_ms = (time.perf_counter() - started) * 1000
        return result

    def read_cameras(self):
        started = time.perf_counter()
        result = super().read_cameras()
        self._cameras_read_ms = (time.perf_counter() - started) * 1000
        return result

    def get_raw_observation(self):
        raw_obs = super().get_observation()
        # TODO: Remove temporary blank-camera support once all cameras are connected.
        for camera_id in (self.side_camera_id, self.wrist_camera_id):
            if camera_id and camera_id.rsplit("_", 1)[0] in self.blank_camera_serials:
                raw_obs.setdefault("image", {})[camera_id] = np.zeros(
                    (*self.image_size, 3), dtype=np.uint8
                )
        self.prev_obs = raw_obs
        return raw_obs

    def transform_observation(self, raw_obs):
        # match the input of DroidDataset
        if 'prepared_images' in raw_obs and all(k in raw_obs['prepared_images'] for k in (self.side_camera_id, self.wrist_camera_id)):
            images, intr = raw_obs['prepared_images'], raw_obs['prepared_intrinsics']
        else:
            images, intr = prepare_images(raw_obs, (self.side_camera_id, self.wrist_camera_id),
                                          self.camera_crops, self.camera_resolutions, self.image_size)
        side_img, wrist_img = images[self.side_camera_id], images[self.wrist_camera_id]
        data_dict = {
            "exterior_image_1_left": side_img,
            "exterior_image_2_left": side_img,
            "wrist_image_left": wrist_img,
            "cartesian_position": raw_obs["robot_state"]["cartesian_position"],
            "gripper_position": raw_obs["robot_state"]["gripper_position"],
            "prompt": self.language_instruction,
        }
        if "camera_intrinsics" in raw_obs and "camera_extrinsics" in raw_obs:
            data_dict["camera_intrinsics"] = intr
            data_dict["camera_extrinsics"] = raw_obs["camera_extrinsics"]
        return data_dict

    def get_observation(self):
        started = time.perf_counter()
        self._state_read_ms = self._cameras_read_ms = None
        raw_obs = self.get_raw_observation()
        raw_finished = time.perf_counter()
        if self.video_dir:
            # Retain only selected, owned images. The async worker converts each
            # view independently; policy crop/mirror does not mutate raw images.
            images = raw_obs.get("image", {})
            for view, camera_id in (("side", self.side_camera_id),
                                    ("wrist", self.wrist_camera_id),
                                    ("record", self.record_camera)):
                if camera_id and camera_id in images:
                    frame = images[camera_id]
                    if self._video_writer is None:
                        frame = _prepare_video_frame(view, frame)
                    self._video_frames[view].append(frame)
        video_finished = time.perf_counter()
        observation = self.transform_observation(raw_obs)
        finished = time.perf_counter()
        self.observation_timing = dict(
            raw_observation_ms=(raw_finished - started) * 1000,
            video_frame_ms=(video_finished - raw_finished) * 1000,
            transform_ms=(finished - video_finished) * 1000,
            total_ms=(finished - started) * 1000,
        )
        for key, value in (("robot_state_ms", self._state_read_ms),
                           ("cameras_ms", self._cameras_read_ms)):
            if value is not None:
                self.observation_timing[key] = value
        # WS wall-clock stamps and SDK IMAGE stamps are epoch milliseconds.
        # Background read durations are not additive parts of cameras_ms,
        # which measures the foreground buffer lookup.
        timestamps = raw_obs.get("timestamp", {}).get("cameras", {})
        selected_ms = timestamps.get('buffer_selected_ms', time.time_ns()/1e6)
        self.observation_metadata = dict(frame_received_ms={}, selected_ms=selected_ms,
                                         buffer_sequence=timestamps.get('buffer_sequence'))
        for view, camera_id in (("side", self.side_camera_id), ("wrist", self.wrist_camera_id)):
            if camera_id:
                serial = camera_id.rsplit("_", 1)[0]
                received = timestamps.get(serial + '_frame_received')
                if received is not None:
                    self.observation_metadata['frame_received_ms'][view] = received
                    self.observation_timing[view + '_frame_age_ms'] = selected_ms - received
                begin, end = timestamps.get(serial + "_read_start"), timestamps.get(serial + "_read_end")
                if begin is not None and end is not None:
                    self.observation_timing[view + "_grab_ms"] = float(end - begin)
                returned = timestamps.get(serial + "_read_return")
                # Keep negative start-minus-image values: grab may wait for a
                # frame whose timestamp is newer than the call's start.
                for name, finish, start in (
                    ('image_age_at_read_start_ms', begin, received),
                    ('image_age_at_grab_end_ms', end, received),
                    ('image_age_at_read_return_ms', returned, received),
                    ('retrieve_process_ms', returned, end),
                    ('read_total_ms', returned, begin),
                    ('read_return_to_selected_ms', selected_ms, returned),
                ):
                    if finish is not None and start is not None:
                        self.observation_timing[view + '_' + name] = float(finish - start)
        return observation

    def reached_boundary(self, raw_obs):
        pos = np.asarray(raw_obs["robot_state"]["cartesian_position"][:3], dtype=np.float64)
        lows, highs = self.bounds[:, 0], self.bounds[:, 1]
        reached = bool((pos <= lows).any() or (pos >= highs).any())
        return reached

    def step(self, action):
        self._steps_since_reset += 1
        
        action = np.asarray(action, dtype=np.float64)
        # to handle different action spaces
        action = action[:self.DoF]

        if self.bounds is not None and self.prev_obs is not None and len(action) >= 3:
            # Block motion that would push further out of cartesian bounds.
            pos = np.asarray(self.prev_obs["robot_state"]["cartesian_position"][:3], dtype=np.float64)
            lows = np.asarray(self.bounds[:, 0], dtype=np.float64)
            highs = np.asarray(self.bounds[:, 1], dtype=np.float64)
            for axis in range(3):
                if (pos[axis] <= lows[axis] and action[axis] < 0) or (
                    pos[axis] >= highs[axis] and action[axis] > 0
                ):
                    action[axis] = 0.0
        executed_action = np.array(action, dtype=np.float64)

        # Immediately before the DROID update RPC, after physical workspace clipping.
        self.last_action_send_ms = time.time_ns()/1e6
        action_info = super().step(action)
        a = np.asarray(action).reshape(-1)
        self._last_gripper_velocity = float(action_info.get("gripper_velocity", a[-1] if len(a) > 0 else 0.0))
        action_info["executed_action"] = executed_action
        return action_info

    def auto_reset_due(self):
        if self.ignore_auto_reset:
            return False
        due = (self._steps_since_reset >= self.auto_reset_steps)
        if due: print(f"Timeout...")
        return due

    @property
    def steps_since_reset(self):
        return self._steps_since_reset

    def close(self):
        try:
            self.camera_reader.disable_cameras()
            super().close()
        except Exception:
            pass
        finally:
            writer = getattr(self, "_video_writer", None)
            if writer is not None:
                self._video_writer = None
                writer.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

class PickBlocksEnv(DroidEnv):
    """Pick-only: success from robot state (partial gripper close, lifted z, gripper closing)."""

    def __init__(
        self,
        move_up_steps=2,
        move_up_velocity=1,
        success_reset_mode="offset",
        success_reset_randomize_magnitude=0.02,
        success_reset_randomize_min_magnitude=0.0,
        success_reset_drop_height_offset=0.0,
        success_height=0.2,
        success_gripper_range=(0.3, 0.5),
        success_consecutive_steps=6,
        record_resolution=None,
        record_fps=None,
        record_post_roll=1.0,
        eval_post_done_sleep_s=0.0,
        env_usage="train",
        release_unused_cameras=True,
        **kwargs,
    ):
        if success_reset_mode not in ("bounds", "offset"):
            raise ValueError("success_reset_mode must be 'bounds' or 'offset'")
        self.success_reset_mode = success_reset_mode
        if success_reset_mode == "bounds":
            bounds = np.asarray(kwargs.get("bounds"), dtype=np.float64)
            if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
                    or np.any(bounds[:, 0] >= bounds[:, 1])):
                raise ValueError("Bounds drop requires finite, increasing XYZ bounds")
            # Middle half of each physical-base XY interval, before model mirroring.
            margin = (bounds[:2, 1] - bounds[:2, 0]) * .25
            self._success_drop_xy_bounds = bounds[:2] + np.column_stack((margin, -margin))
        # Set before super().__init__, which may read cameras.
        self._recorder = None
        self._recording_pending = False
        self._release_unused_cameras = bool(release_unused_cameras)
        self._unused_cameras_released = False
        super().__init__(**kwargs)
        self._move_up_steps = int(move_up_steps)
        self._move_up_velocity = float(move_up_velocity)
        self.success_reset_randomize_magnitude = float(success_reset_randomize_magnitude)
        self.success_reset_randomize_min_magnitude = float(success_reset_randomize_min_magnitude)
        self.success_reset_drop_height_offset = float(success_reset_drop_height_offset)
        self.success_height = float(success_height)
        self.success_gripper_range = tuple(float(v) for v in success_gripper_range)
        self.success_consecutive_steps = int(success_consecutive_steps)
        self.camera_reader.set_trajectory_mode()
        self.pick_detector = None
        self._init_detector()

        # Optional HQ clip: record_camera is a bare ZED serial the policy never reads, so the
        # recorder opens that camera itself at record quality (the SDK locks each one to a
        # single process). Tasks that leave record_camera unset keep the base frame buffer.
        self.record_post_roll = float(record_post_roll)   # seconds of clip kept after the verdict
        # Eval only: seconds the arm holds where the episode ended before reset() homes it.
        self.post_done_sleep_s = float(eval_post_done_sleep_s) if str(env_usage) == "eval" else 0.0
        self._held_after_done = False
        if self.record_camera:
            if not self.video_dir:
                raise ValueError("record_camera is set but video_dir is empty; recordings are required")
            release_zed_from_reader(self.camera_reader, self.record_camera)
            self._recorder = ZedRecorder(self.video_dir, serial=self.record_camera,
                                         resolution=record_resolution, fps=record_fps,
                                         encoder_threads=self.video_encoder_threads)

    def _before_reset(self):
        drop = self.done and self.success
        # Consume the result before any RPC: a failed reset or repeated READY reset
        # must never replay a previous successful episode's drop.
        self.done, self.success = False, False
        if self.pick_detector is not None:
            self.pick_detector.reset_sequence()
        if self._recorder is not None:
            self._recorder.stop()  # close out the clip of the episode that just ended
            self._recording_pending = True
        self._held_after_done = False
        if not drop:
            return
        if self.success_reset_mode == "bounds":
            # Keep holding the cube while homing. Read that pose to retain reset Z
            # and orientation, then send an absolute target through the existing RPC.
            self._robot.update_joints(self.reset_joints, velocity=False, blocking=True)
            if getattr(self, '_deferred_reset_guard', False):
                from client.real_utils.reset_guard import verify_joint_home
                from expo_ft.env.reset_guard import EpisodeStartCancelled
                guard = verify_joint_home(self)
                if guard['state'] == 'blocked':
                    raise EpisodeStartCancelled(guard)
            target = np.asarray(self._robot.get_ee_pose(), dtype=np.float64).copy()
            if target.shape != (6,) or not np.isfinite(target).all():
                raise ValueError("Drop requires a finite six-value reset pose")
            target[:2] = np.random.uniform(self._success_drop_xy_bounds[:, 0],
                                           self._success_drop_xy_bounds[:, 1])
            self._robot.update_pose(target, velocity=False, blocking=True)
            print("success drop target in physical base frame: ", target)
        else:
            # Legacy dynamic-pick offsets retain their minimum magnitude and Z offset.
            lo = self.success_reset_randomize_min_magnitude
            hi = self.success_reset_randomize_magnitude
            mags = np.random.uniform(lo, hi, size=2)
            signs = np.random.choice([-1.0, 1.0], size=2)
            cartesian_noise = np.array([
                signs[0] * mags[0], signs[1] * mags[1],
                self.success_reset_drop_height_offset, 0.0, 0.0, 0.0,
            ], dtype=np.float64)
            self._robot.update_joints(self.reset_joints, velocity=False, blocking=True,
                                      cartesian_noise=cartesian_noise)
            print("success drop with random x/y offset (and z drop offset): ", cartesian_noise)

        # open gripper
        self._robot.update_gripper(0, velocity=False, blocking=True)
        time.sleep(1)
        # move up
        super().move_up(steps=1, velocity=2)
        time.sleep(1)

    def step(self, action):
        if self._recording_pending:
            self._recorder.start()
            self._recording_pending = False
        return super().step(action)

    def get_info_for_step(self, raw_obs=None, *, manual_override=None):
        done, success, reward, mask = super().get_info_for_step(raw_obs, manual_override=manual_override)
        if done and self._recorder is not None:
            self._hold_after_done(self.record_post_roll)  # keep the clip running past the verdict
            self._recorder.stop()
        return done, success, reward, mask

    def _hold_after_done(self, extra=0.0):
        """Hold the arm where the episode ended, once per episode."""
        hold = max(float(extra), self.post_done_sleep_s)
        if hold > 0 and not self._held_after_done:
            time.sleep(hold)
        self._held_after_done = True

    def read_cameras(self):
        # Release the ZEDs this task never reads (the SDK locks each one to this process).
        # Only needed when the recorder owns one of them; otherwise every camera stays open.
        if (self._recorder is not None and self._release_unused_cameras
                and not self._unused_cameras_released):
            self._unused_cameras_released = True
            release_unused_zeds(
                self.camera_reader,
                [self.side_camera_id, self.wrist_camera_id, self.record_camera],
            )
        return super().read_cameras()

    def detect(self, raw_obs):
        robot_state = raw_obs["robot_state"]
        return bool(
            self.pick_detector.detect(
                gripper_position=robot_state["gripper_position"],
                cartesian_position=robot_state["cartesian_position"],
                gripper_velocity=getattr(self, "_last_gripper_velocity", None),
            )
        ), False

    def _init_detector(self):
        self.pick_detector = PickBlocksDetector(
            success_height=self.success_height,
            success_gripper_range=self.success_gripper_range,
            consecutive_steps=self.success_consecutive_steps,
        )

    def close(self):
        if getattr(self, "_recorder", None) is not None:
            try:
                self._recorder.close()
            except Exception:
                pass
        super().close()

class Light2Env(DroidEnv):
    """Light task 2: success when yellow plug is no longer visible (unplugged).

    Uses LightPlugDetector to count yellow pixels in a bounding box ROI.
    Success when yellow pixel count drops below max_yellow_pixels for
    consecutive_frames in a row.
    """

    def __init__(
        self,
        detector_image_key="27904255_left",
        max_yellow_pixels=100,
        consecutive_frames=5,
        detect_size=384,
        pre_reset_joints=None,
        success_reset_randomize_magnitude=0.06,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.detector_image_key = detector_image_key
        self.max_yellow_pixels = int(max_yellow_pixels)
        self.consecutive_frames = int(consecutive_frames)
        self.detect_size = detect_size
        self.pre_reset_joints = np.array(pre_reset_joints) if pre_reset_joints is not None else None
        self.success_reset_randomize_magnitude = float(success_reset_randomize_magnitude)
        self.light_detector = None
        self._init_detector()

    def _init_detector(self):
        self.light_detector = LightPlugDetector(
            detector_image_key=self.detector_image_key,
            max_yellow_pixels=self.max_yellow_pixels,
            consecutive_frames=self.consecutive_frames,
            detect_size=self.detect_size,
        )

    def _before_reset(self):
        if self.light_detector is not None:
            self.light_detector.reset_sequence()
        self._robot.update_gripper(1, velocity=False, blocking=True)
        vel = np.array([-0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for _ in range(3):
            self.update_robot(vel, action_space="cartesian_velocity", gripper_action_space="velocity", blocking=True)
        if self.pre_reset_joints is not None:
            mag = self.success_reset_randomize_magnitude
            cartesian_noise = np.array([
                np.random.uniform(-mag, mag),
                np.random.uniform(-mag, mag),
                0.0, 0.0, 0.0, 0.0,
            ], dtype=np.float64)
            self._robot.update_joints(self.pre_reset_joints, velocity=False, blocking=True, cartesian_noise=cartesian_noise)
            print("pre-reset with random x/y offset: ", cartesian_noise)
        self._robot.update_gripper(0, velocity=False, blocking=True)
        time.sleep(1)

    def detect(self, raw_obs):
        if self.light_detector is not None:
            return self.light_detector.detect(raw_obs)
        return False, False


__all__ = [
    "DroidEnv",
    "PickBlocksEnv",
    "Light2Env",
]
