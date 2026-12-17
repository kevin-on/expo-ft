"""Pick task: DROID real robot, pick up the cube."""

from configs.task import real_base

try:
    from client.envs.droid_env import PickBlocksEnv
except Exception:
    print("Not importing droid env [module]")


def get_config():
    config = real_base.get_config()

    try:
        config.env = PickBlocksEnv
    except Exception:
        print("Not importing droid env [env]")

    config.env_name = "pick"
    config.language_instruction = "pick up the cube"

    config.camera_kwargs.hand_camera.camera_fps = 15
    config.camera_kwargs.varied_camera.camera_fps = 15
    config.camera_kwargs.varied_camera.capture_resolution = "1080p"

    # Physical robot base frames, before any model-frame mirroring.
    config.robot_workspaces = {
        "0": dict(
            bounds=[[0.37569, 0.55683], [-0.20414, -0.04981], [0.1, 0.45]],
            reset_joints=[
                -0.20995794236660004, 0.08763495087623596, -0.05272112786769867,
                -2.4447317123413086, 0.015352600254118443, 2.5280442237854004, -0.35601145029067993,
            ],
        ),
        "1": dict(
            bounds=[[0.37569, 0.55683], [0.04981, 0.20414], [0.1, 0.45]],
            reset_joints=[
                0.19057147204875946, 0.09065241366624832, 0.07822838425636292,
                -2.437016248703003, -0.01811368204653263, 2.5242793560028076, 0.36346545815467834,
            ],
        ),
    }

    config.auto_reset_steps = 80

    # Pick task: no rotation needed; edit only on xyz and gripper
    config.edit_action_xyzg = True

    config.center_drop_after_success = True

    # spacemouse scaling
    config.collect_max_lin_vel = 0.5
    config.collect_max_rot_vel = 0.1

    return config
