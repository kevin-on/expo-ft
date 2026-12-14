"""Replay prompt fallback through real OpenPI transforms, without model assets."""
from types import SimpleNamespace
import unittest

import numpy as np
from openpi import transforms
from openpi.training.config import DataConfig

# Match train_multi_robot: initialize learner modules before importing replay.
import expo_ft.agents
from expo_ft.data.replay_buffer import PiReplayBuffer


class ReplayPromptTest(unittest.TestCase):
    def test_missing_prompt_uses_task_and_explicit_prompt_is_preserved(self):
        data_config = DataConfig(repack_transforms=transforms.Group(inputs=[
            transforms.RepackTransform({"prompt": "prompt", "state": "state"}),
        ]))
        config = SimpleNamespace(
            data=SimpleNamespace(create=lambda *_: data_config), assets_dirs=None,
            model=SimpleNamespace(action_dim=2, action_horizon=2, max_token_len=4),
        )
        buffer = PiReplayBuffer(np.zeros(2), 2, config, skip_norm_stats=True,
                                resize_size=2, task_description="pick up the cube")
        state = np.array([0.25, -0.5], dtype=np.float32)
        for prompt, expected in ((None, "pick up the cube"), ("place the cube", "place the cube")):
            with self.subTest(prompt=prompt):
                observation = {"state": state.copy()}
                if prompt is not None:
                    observation["prompt"] = np.asarray(prompt)
                result = buffer._transform(observation)
                self.assertEqual(result["prompt"].item(), expected)
                np.testing.assert_array_equal(result["state"], state)
                self.assertEqual(result["state"].dtype, state.dtype)


if __name__ == "__main__":
    unittest.main()
