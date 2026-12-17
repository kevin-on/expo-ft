import ml_collections
import numpy as np

def get_config():
    config = ml_collections.ConfigDict()

    config.env_type = "droid"
    
    # DROID action stream names used when loading and converting datasets.
    config.action_space = "cartesian_velocity"
    config.gripper_action_space = "velocity"

    config.reset_joint_tolerance_rad = 0.1
    
    # Robot initial position randomization around reset_joints.
    config.reset_random = False
    config.randomize_low = np.array([0.0, 0.0, 0.0, 0, 0, 0, 0])
    config.randomize_high = np.array([0.0, 0.0, 0.0, 0, 0, 0, 0])

    # Observation image resize and control loop frequency.
    config.image_size = (180, 320)
    config.control_hz = 10

    # The robot profile selects the physical cameras and eyes.
    config.camera_kwargs = {
        "hand_camera": dict(image=True, depth=False, capture_resolution="720p", camera_fps=30),
        "varied_camera": dict(image=True, depth=False, capture_resolution="720p", camera_fps=30),
    }
    config.record_fps = None  # Dedicated HQ camera disabled for this task.

    # Action-shaped zero used for env/replay-buffer initialization.
    config.example_action = np.array([[ 0., 0., 0., 0., 0., 0., 0.]])

    # Edit actor: when True, only apply the edit to xyz and gripper (not rotation). Use for tasks that don't need rotation.
    config.edit_action_xyzg = False

    return config

