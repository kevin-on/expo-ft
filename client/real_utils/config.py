"""Shared task loading and hardware-only robot profile overrides."""
import json
import os
from typing import Optional

import numpy as np

from expo_ft.env.contract import TASK_KEYS


def apply_robot_config(task, robot_config_path):
    if robot_config_path:
        with open(robot_config_path) as file:
            robot = json.load(file)
        if set(robot) & set(TASK_KEYS):
            raise ValueError('Robot config cannot override common task settings')
        for key, value in robot.items():
            current = task.get(key)
            task[key] = np.asarray(value, dtype=current.dtype) if isinstance(current, np.ndarray) else value
    return task


def load_task_config(config_path: Optional[str], robot_config_path=None):
    """Load task config from a FILE PATH (or a dotted module path), like config_flags.

    A .py path is loaded by location, not turned into a dotted module name: config file
    names carry speed factors ("hang0.5speed.py") and a dot in the stem is a package
    separator to __import__, so the dotted route cannot import them at all.
    """
    if config_path is None:
        return None

    if config_path.endswith('.py'):
        import importlib.util
        path = os.path.abspath(config_path)
        if not os.path.exists(path):
            raise ImportError(f"Task config '{config_path}' does not exist (looked at {path})")
        # A name, not a module path: the stem may hold dots, and nothing imports it back.
        spec = importlib.util.spec_from_file_location(
            f"_task_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise ImportError(f"Failed to load task config from '{config_path}': {e}")
    else:
        try:
            module = __import__(config_path.replace('/', '.'), fromlist=['get_config'])
        except Exception as e:
            raise ImportError(f"Failed to load task config from '{config_path}': {e}")

    return apply_robot_config(module.get_config(), robot_config_path)
