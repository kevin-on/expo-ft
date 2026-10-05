"""Shared model inputs and the task settings checked before opening hardware."""

IMAGE_KEYS = ('exterior_image_1_left', 'exterior_image_2_left', 'wrist_image_left')
MODEL_KEYS = (*IMAGE_KEYS, 'cartesian_position', 'gripper_position')
TASK_KEYS = ('auto_reset_steps', 'control_hz', 'action_space', 'gripper_action_space', 'language_instruction')


def model_inputs(observation):
    result = {key: observation[key] for key in MODEL_KEYS}
    if 'prompt' in observation:
        result['prompt'] = observation['prompt']
    return result


def task_settings(task):
    return {key: task[key] for key in TASK_KEYS}


def validate_task(task, expected):
    if expected is None or set(expected) != set(TASK_KEYS):
        raise ValueError(f'expected_task_settings must contain exactly {TASK_KEYS}')
    for key in TASK_KEYS:
        if task[key] != expected[key]:
            raise ValueError(f'Task mismatch for {key}: expected {expected[key]!r}, got {task[key]!r}')
