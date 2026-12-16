""" Test the spacemouse output. """
import threading
import time
import numpy as np
from typing import Tuple

from client.real_utils.spacemouse_device import AXIS_INPUT_TIMEOUT, open_spacemouse


def spacemouse_policy(task):
    if "robot_id" in task and not task.get("spacemouse_device_path") and "spacemouse_device_number" not in task:
        raise ValueError("Robot profile requires a SpaceMouse device path or number")
    return SpaceMousePolicy(
        max_lin_vel=task.collect_max_lin_vel,
        max_rot_vel=task.collect_max_rot_vel,
        device_number=task.get("spacemouse_device_number", 0),
        device_path=task.get("spacemouse_device_path"),
        device_model=task.get("spacemouse_model"),
    )


class SpaceMousePolicy:
    def __init__(self, max_lin_vel=1, max_rot_vel=1, device_number=0, device_path=None, device_model=None):
        self.movement_enabled = False
        self._gripper_pressed = False
        self.max_lin_vel = max_lin_vel
        self.max_rot_vel = max_rot_vel
        self.spacemouse = SpaceMouseExpert(device_number, device_path, device_model)
        # One-shot flags for keyboard A/B (e.g. calibration); set by GUI, read and cleared by get_info()
        self._virtual_success = False
        self._virtual_failure = False
        
    def get_action(self):
        return self.spacemouse.get_action()

    def forward(self, obs, include_info=False):
        """Forward pass: get action from spacemouse and return 7D action (6D velocities + 1D gripper).
        
        Args:
            obs: Observation dictionary (not used, but required for API compatibility)
            include_info: If True, return (action, info_dict), else return action only.
            
        Returns:
            If include_info=False: 7D numpy array [lin_vel(3), rot_vel(3), gripper(1)]
            If include_info=True: (action, info_dict) tuple
        """
        # Get raw action and buttons from spacemouse
        raw_action, buttons = self.spacemouse.get_action()
        
        # if have movement and movement_enabled is False, set movement_enabled to True
        if not self.movement_enabled and np.linalg.norm(raw_action[:-1]) > 0.0001:
            self.movement_enabled = True
        
        # Scale velocities
        lin_vel = raw_action[:3] * self.max_lin_vel
        rot_vel = raw_action[3:6] * self.max_rot_vel
        
        # Gripper control: button 0 typically controls gripper
        # 1.0 = open, -1.0 = close (matching VRPolicy convention)
        if len(buttons) > 0 and buttons[0]:
            gripper_vel = 1.0  # Close gripper
        else:
            gripper_vel = -1.0   # Open gripper
        
        # Concatenate to 7D action
        action = np.concatenate([lin_vel, rot_vel, [gripper_vel]])
        
        # Clip to [-1, 1] range
        action = np.clip(action, -1.0, 1.0)
        gripper_pressed = bool(buttons[0]) if buttons else False
        gripper_changed = gripper_pressed != self._gripper_pressed
        self._gripper_pressed = gripper_pressed
        if include_info:
            info_dict = {"button_pressed": bool(any(buttons)), "gripper_changed": gripper_changed}
            return action, info_dict
        else:
            return action
    
    def set_virtual_success(self, value=True):
        """Set one-shot 'A' for calibration etc. Cleared on next get_info()."""
        self._virtual_success = bool(value)

    def set_virtual_failure(self, value=True):
        """Set one-shot 'B' for calibration etc. Cleared on next get_info()."""
        self._virtual_failure = bool(value)

    def get_info(self):
        success = self._virtual_success
        failure = self._virtual_failure
        self._virtual_success = False
        self._virtual_failure = False
        return {
            "movement_enabled": self.movement_enabled,
            "success": success,
            "failure": failure,
            "controller_on": True,
        }

    def reset_state(self):
        self.movement_enabled = False
        self._virtual_success = False
        self._virtual_failure = False

class SpaceMouseExpert:
    """Read SpaceMouse reports in the background for collection and intervention."""

    def __init__(self, device_number=0, device_path=None, device_model=None):
        self.device = open_spacemouse(device_number, device_path, device_model)
        self.state_lock = threading.Lock()
        self.reader_error = None
        self.latest_action = np.zeros(6, dtype=np.float64)
        # PySpaceMouse refreshes state.t even for button-only reports.
        self.device.dof_callback = self._update_axes
        self._read_once()  # Nonblocking, so an idle mouse needs no operator input.
        self.thread = threading.Thread(target=self._read_spacemouse, daemon=True)
        self.thread.start()

    def _update_axes(self, state):
        with self.state_lock:
            self.latest_action[:] = -state.y, state.x, state.z, -state.roll, -state.pitch, -state.yaw
            self.last_axis_at = time.monotonic()

    def _read_once(self):
        state = self.device.read()
        if state is None:
            raise RuntimeError("SpaceMouse disconnected")
        with self.state_lock:
            self.latest_buttons = list(state.buttons) if hasattr(state.buttons, '__iter__') else [state.buttons]

    def _read_spacemouse(self):
        try:
            while True:
                self._read_once()
                time.sleep(0.001)
        except Exception as exc:
            with self.state_lock:
                self.reader_error = exc

    def get_action(self) -> Tuple[np.ndarray, list]:
        with self.state_lock:
            if self.reader_error is not None:
                raise RuntimeError(f"SpaceMouse read failed: {self.reader_error}") from self.reader_error
            if np.any(self.latest_action) and time.monotonic() - self.last_axis_at > AXIS_INPUT_TIMEOUT:
                raise RuntimeError("SpaceMouse axis reports stopped")
            return self.latest_action.copy(), self.latest_buttons.copy()


def test_spacemouse():
    """Test the SpaceMouseExpert class.

    This interactive test prints the action and buttons of the spacemouse at a rate of 10Hz.
    The user is expected to move the spacemouse and press its buttons while the test is running.
    It keeps running until the user stops it.

    """
    spacemouse = SpaceMouseExpert()
    with np.printoptions(precision=3, suppress=True):
        while True:
            start_time = time.time()
            action, buttons = spacemouse.get_action()
            print(f"Spacemouse action: {action}, buttons: {buttons}")
            elapsed = time.time() - start_time
            print(f"Time taken to get action: {elapsed} seconds")
            time.sleep(1/15)  # 15Hz


def main():
    """Call spacemouse test."""
    test_spacemouse()


if __name__ == "__main__":
    main()
