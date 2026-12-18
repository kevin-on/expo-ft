"""Policy refresh with CPU JAX and tiny NNX states."""
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.training.utils import TrainState

from expo_ft.agents.alg.expo import EXPOLearner, EXPOPolicy


def assert_same_tree(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)


def test_refresh_keeps_frozen_buffers_and_latest_trainable_precision():
    trainable = nnx.All(nnx.Param, nnx.Not(lambda path, _: path == ("backbone",)))
    params = nnx.State({
        "backbone": nnx.Param(jnp.array([1, -0.25], dtype=jnp.bfloat16)).to_state(),
        "adapter": nnx.Param(jnp.array([1.000123, -0.33331], dtype=jnp.float32)).to_state(),
    })
    tx = optax.adam(1e-3)
    state = TrainState(step=jnp.array(0), params=params, model_def=nnx.graphdef(nnx.Linear(1, 1, rngs=nnx.Rngs(0))),
                       tx=tx, ema_decay=None,
                       opt_state=tx.init(params.filter(trainable)))

    @jax.jit
    def train_step(state):
        selected = state.params.filter(trainable)
        grads = jax.grad(lambda p: jnp.sum(p["adapter"].value ** 2))(selected)
        updates, opt_state = state.tx.update(grads, state.opt_state, selected)
        return state.replace(step=state.step + 1, opt_state=opt_state,
                             params=nnx.State.merge(state.params,
                                                    optax.apply_updates(selected, updates)))

    agent = SimpleNamespace(
        actor=SimpleNamespace(infer_sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
                              train_config=SimpleNamespace(trainable_filter=trainable)),
        actor_train_state=state, N=2, n_edit_samples=2, edit_scale=0.1, edit_action_xyzg=True,
        num_qs=2, num_min_qs=1, action_dim=7, state_dim=8, replan_steps=1, action_horizon=2,
        resize_size=8, freeze_encoder=True, critic_camera_keys=("base_0_rgb",),
        **{name: SimpleNamespace(apply_fn=None, params=jnp.array([value], dtype=jnp.float32))
           for name, value in (("batch_encoder", 1.000123), ("edit_actor", 2.000123),
                               ("target_critic", 3.000123))},
    )
    policy = EXPOPolicy.from_learner(agent)
    assert agent.actor_train_state.opt_state is state.opt_state
    assert policy.actor_state.opt_state == ()
    assert_same_tree(policy.actor_state.params, params)
    frozen = policy.actor_state.params["backbone"].value
    for _ in range(3):
        previous = policy
        agent.actor_train_state = train_step(agent.actor_train_state)
        for key in ("batch_encoder", "edit_actor", "target_critic"):
            getattr(agent, key).params += 0.00123
        weights = EXPOLearner.policy_params(agent)
        assert set(weights["actor"]) == {"adapter"}
        policy = policy.replace_params(weights)
        assert policy.actor_state.opt_state == ()
        assert jax.tree.leaves(agent.actor_train_state.opt_state)
        assert_same_tree(policy.actor_state.params, agent.actor_train_state.params)
        assert policy.actor_state.params["backbone"].value is frozen
        assert not np.array_equal(policy.actor_state.params["adapter"].value,
                                  previous.actor_state.params["adapter"].value)
        for key in ("batch_encoder", "edit_actor", "target_critic"):
            assert_same_tree(getattr(policy, key), getattr(agent, key).params)
            assert not np.array_equal(getattr(policy, key), getattr(previous, key))

    # Loading different base weights must rebuild without the previous cache.
    restored = agent.actor_train_state.replace(params=nnx.State.merge(
        agent.actor_train_state.params,
        nnx.State({"backbone": nnx.Param(jnp.array([4, 5], dtype=jnp.bfloat16)).to_state()}),
    ))
    agent.actor_train_state = restored
    rebuilt = EXPOPolicy.from_learner(agent)
    assert_same_tree(rebuilt.actor_state.params, restored.params)
