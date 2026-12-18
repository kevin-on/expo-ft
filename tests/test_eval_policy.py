"""Exercise policy warmup, RNG isolation, and dispatch checks with CPU JAX."""
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import sys
import time
import types
from types import SimpleNamespace

import jax
from ml_collections import ConfigDict
import numpy as np
import pytest

import eval_multi_robot as evaluator
from expo_ft.env.contract import IMAGE_KEYS


@jax.tree_util.register_dataclass
@dataclass
class State:
    params: object
    opt_state: object


@pytest.fixture
def policy_setup(monkeypatch, tmp_path):
    calls = SimpleNamespace(initialized=0, built=0, restored=0, cached=0, closed=0,
                            active=0, max_active=0, inputs=[], keys=[], output=None)
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])

    class Actor:
        infer_sharding = sharding

        def process_raw_inputs(self, observation, action_dim, resize):
            calls.inputs.append({key: (np.asarray(value).shape, np.asarray(value).dtype)
                                 for key, value in observation.items()})
            assert action_dim == 7 and resize == 4
            return {"state": np.zeros((1, 8), np.float32),
                    "image": {"base_0_rgb": np.zeros((1, 4, 4, 3), np.float32)}}

        def sample_actions(self, inputs, state, key, train, num_samples):
            assert not train and num_samples == 1
            assert state.opt_state == ()
            calls.active += 1
            calls.max_active = max(calls.active, calls.max_active)
            calls.keys.append(np.asarray(key).copy())
            time.sleep(0.002)
            actions = jax.random.uniform(key, (1, 4, 7))
            calls.active -= 1
            return actions, {}

        def process_transformed_outputs(self, actions):
            if calls.output is not None:
                return np.asarray(calls.output)[None]
            return actions * 2

        @staticmethod
        def initialize(*args, **kwargs):
            calls.initialized += 1
            assert kwargs["default_prompt"] == "pick cube"
            return Actor(), State(np.zeros(1), (np.ones(1),)), None

    actor = Actor()
    state = State(np.zeros(1), ())

    class Agent:
        rng = jax.random.PRNGKey(999)

        def replace(self, **kwargs):
            result = copy.copy(self)
            result.__dict__.update(kwargs)
            return result

        def cache_infer_params(self):
            calls.cached += 1
            return self

        def sample_actions(self, observation):
            inputs = actor.process_raw_inputs(observation, 7, 4)
            key, rng = jax.random.split(self.rng)
            actions, _ = actor.sample_actions(inputs, state, key, False, 1)
            # A second split exercises EXPO's own advancement, independent of SFT.
            rng, _ = jax.random.split(rng)
            return actor.process_transformed_outputs(actions)[0], self.replace(rng=rng), {}

    def build(*args):
        calls.built += 1
        return actor, state, None, {}, {}

    def restore(manager, agent, step):
        calls.restored += 1
        assert step == 12
        return agent

    def close():
        calls.closed += 1

    def module(name, **values):
        fake = types.ModuleType(name)
        fake.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, fake)
        return fake

    module("expo_ft.agents.vla.pi05", Pi05Agent=Actor, build_pi05=build)
    sft_config = SimpleNamespace(model=SimpleNamespace(action_horizon=4),
                                 data=SimpleNamespace(output_action_dim=7))
    pi05 = SimpleNamespace(train_config=sft_config, resize_size=4, agent_kwargs={})
    module("openpi.training", sharding=SimpleNamespace(DATA_AXIS="data", make_mesh=lambda _: (
        jax.sharding.Mesh(np.asarray(jax.devices()), ("data",)))))
    manager = SimpleNamespace(all_steps=lambda: [10, 12], close=close)
    module("expo_ft.agents", initialize_checkpoint_dir=lambda *a, **kw: (manager, None))
    module("expo_ft.agents.alg.batch_utils", CRITIC_CAMERA_KEYS=("base_0_rgb",),
           stack_critic_cameras=lambda images, keys: images[keys[0]])
    module("expo_ft.agents.alg.expo_ft", load_agent=lambda *args: Agent(), restore_checkpoint=restore)
    (tmp_path / "checkpoints").mkdir()
    args = SimpleNamespace(policy="sft", seed=23, fsdp_devices=1, robot_ids=[0, 1],
                           sft_checkpoint=tmp_path / "sft", training_run=tmp_path, checkpoint_step=None)
    task = ConfigDict(dict(language_instruction="pick cube", edit_action_xyzg=True, image_size=(6, 8)))
    observation = {key: np.full((6, 8, 3), 128, np.uint8) for key in IMAGE_KEYS}
    observation.update(cartesian_position=np.zeros(6), gripper_position=np.zeros(1), prompt="pick cube")
    return args, task, calls, observation, pi05


@pytest.mark.parametrize("policy", ["sft", "expo"])
def test_warmup_runs_full_inference_without_advancing_robot_rngs(policy_setup, policy):
    args, task, calls, observation, pi05 = policy_setup
    args.policy = policy
    sample, checkpoint = evaluator.load_policy(args, pi05, task, 2)
    assert len(calls.keys) == 1
    assert calls.cached == calls.restored == calls.closed == calls.built == int(policy == "expo")
    assert calls.initialized == int(policy == "sft")
    assert "path" in checkpoint
    warmup_signature = calls.inputs[-1]
    first = sample(1, observation)
    expected_key, _ = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(args.seed), 1))
    np.testing.assert_array_equal(calls.keys[-1], expected_key)
    np.testing.assert_allclose(first, np.asarray(jax.random.uniform(expected_key, (4, 7))) * 2)
    assert calls.inputs[-1] == warmup_signature
    assert isinstance(first, np.ndarray) and first.flags.owndata


@pytest.mark.parametrize("policy", ["sft", "expo"])
def test_robot_rng_sequences_ignore_other_robot_and_selected_order(policy_setup, policy):
    args, task, calls, observation, pi05 = policy_setup
    args.policy = policy
    sample, _ = evaluator.load_policy(args, pi05, task, 2)
    first = [sample(1, observation), sample(0, observation),
             sample(0, observation), sample(1, observation)]
    args.robot_ids = [1, 0]
    reordered, _ = evaluator.load_policy(args, pi05, task, 2)
    second = [reordered(1, observation), reordered(1, observation)]
    args.robot_ids = [1]
    alone, _ = evaluator.load_policy(args, pi05, task, 2)
    for expected, actual, isolated in zip((first[0], first[3]), second,
                                          (alone(1, observation), alone(1, observation))):
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(isolated, expected)
    assert not np.array_equal(first[0], first[1])
    assert not np.array_equal(first[0], first[3])


@pytest.mark.parametrize("policy", ["sft", "expo"])
def test_shared_policy_serializes_concurrent_robot_inference(policy_setup, policy):
    args, task, calls, observation, pi05 = policy_setup
    args.policy = policy
    sample, _ = evaluator.load_policy(args, pi05, task, 2)
    with ThreadPoolExecutor(2) as workers:
        results = list(workers.map(lambda robot_id: sample(robot_id, observation), [0, 1] * 4))
    assert calls.max_active == 1
    assert len(results) == 8 and len(calls.keys) == 9
    assert calls.initialized + calls.built == 1


def test_invalid_chunks_fail_before_dispatch(policy_setup):
    args, task, calls, observation, pi05 = policy_setup
    sample, _ = evaluator.load_policy(args, pi05, task, 2)
    for actions in (np.zeros(7), np.zeros((4, 6)), np.zeros((1, 7)), np.full((4, 7), np.nan)):
        calls.output = actions
        with pytest.raises(ValueError, match=r"finite \(T, 7\)"):
            sample(0, observation)
    calls.output = np.full((4, 7), np.inf)
    with pytest.raises(ValueError, match=r"finite \(T, 7\)"):
        evaluator.load_policy(args, pi05, task, 2)
