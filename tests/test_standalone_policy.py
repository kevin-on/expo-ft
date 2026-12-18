"""Compare standalone and local EXPO including real encoder, edit and Q networks."""
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict
from openpi.training import sharding

from expo_ft.agents.alg.expo import EXPOLearner, EXPOPolicy
from expo_ft.agents.vla.pi05 import Pi05Agent, pi05_init_train_state


def test_standalone_matches_local_after_publish(monkeypatch):
    mesh = sharding.make_mesh(1)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    model = SimpleNamespace(action_dim=8, action_horizon=3,
                            create=lambda key: nnx.Linear(2, 2, rngs=nnx.Rngs(key)))
    config = SimpleNamespace(
        model=model, data=SimpleNamespace(output_action_dim=7),
        weight_loader=SimpleNamespace(load=lambda shapes: shapes),
        freeze_filter=nnx.Nothing, trainable_filter=nnx.Param, ema_decay=0.99)
    options = dict(N=2, n_edit_samples=2, edit_scale=0.2, num_qs=3, num_min_qs=2,
                   encoder_num_filters=4, encoder_stage_sizes=(1,), critic_layer_norm=True,
                   latent_dim_image=8, latent_dim_state=4, hidden_dims=(8,), freeze_pi05_encoder=True)
    task = ConfigDict(dict(language_instruction="pick", edit_action_xyzg=True))
    pi05 = SimpleNamespace(train_config=config, agent_kwargs=options, resize_size=8)

    class Actor:
        infer_sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
        train_config = config
        model_config = model

        def process_raw_inputs(self, obs, *_):
            return dict(state=jnp.zeros((1, 8)), image=dict(base_0_rgb=obs, left_wrist_0_rgb=obs))

        def sample_actions(self, inputs, train_state, rng, train, num_samples):
            return jax.random.uniform(rng, (num_samples, 3, 7)) + train_state.params["bias"].value[0], 0

        def process_transformed_outputs(self, actions):
            return actions

    def initialize(config, mesh, rng, *, inference_only, **kwargs):
        state, _ = pi05_init_train_state(config, rng, mesh, resume=False, inference_only=inference_only)
        assert state.opt_state == () and state.ema_params is None
        assert state.params["kernel"].value.devices() == {jax.devices()[0]}
        return Actor(), state, None

    monkeypatch.setattr(Pi05Agent, "initialize", initialize)
    independent = EXPOPolicy.create(pi05, task, 17, 2)
    state = independent.actor_state.replace(params=nnx.State.merge(
        independent.actor_state.params, nnx.State({"bias": nnx.Param(jnp.ones(2)).to_state()})))
    learner = EXPOLearner.create(
        12, np.zeros((8, 8, 6), np.uint8), np.zeros(7), np.zeros(8), actor=Actor(),
        actor_train_state=state, mesh=mesh, replicated_sharding=replicated, action_horizon=3,
        resize_size=8, freeze_encoder=True, replan_steps=2, edit_action_xyzg=True, **options)
    local = EXPOPolicy.from_learner(learner)
    independent = independent.replace_params(learner.policy_params())
    obs = jnp.ones((1, 8, 8, 3))
    key = jax.random.PRNGKey(42)
    expected, next_key, _ = local.sample_actions(obs, key)
    actual, actual_key, _ = independent.sample_actions(obs, key)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_key, next_key)
