"""Exercise the real cache/update methods with CPU JAX and tiny NNX states.

Load only these methods to avoid unrelated VLA imports and model assets. This
tests cache refresh and precision, not the full EXPO loss or GPU buffer lifetime.
"""
import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace

from flax import nnx
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax


source = Path(__file__).resolve().parents[1] / "expo_ft/agents/alg/expo_ft.py"
learner = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "EXPOLearner")
methods = {"dataclasses": dataclasses, "jax": jax, "nnx": nnx, "DatasetDict": dict}
exec(compile(ast.Module(body=[node for node in learner.body
                             if isinstance(node, ast.FunctionDef)
                             and node.name in ("cache_infer_params", "update")],
                        type_ignores=[]), str(source), "exec"), methods)


class Agent(SimpleNamespace):
    cache_infer_params = methods["cache_infer_params"]
    update = methods["update"]

    def replace(self, **changes):
        return type(self)(**(vars(self) | changes))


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
    state = TrainState(step=jnp.array(0), params=params, apply_fn=None, tx=tx,
                       opt_state=tx.init(params.filter(trainable)))

    @jax.jit
    def train_step(state):
        selected = state.params.filter(trainable)
        grads = jax.grad(lambda p: jnp.sum(p["adapter"].value ** 2))(selected)
        updates, opt_state = state.tx.update(grads, state.opt_state, selected)
        return state.replace(step=state.step + 1, opt_state=opt_state,
                             params=nnx.State.merge(state.params,
                                                    optax.apply_updates(selected, updates)))

    def update_jit(agent, batch, utd_ratio, actor_batch):
        assert agent._infer_cache is None
        assert (batch, utd_ratio, actor_batch) == ("critic", 1, "actor")
        changes = {name: SimpleNamespace(params=component.params + 0.00123)
                   for name, component in vars(agent).items()
                   if name in ("batch_encoder", "edit_actor", "target_critic")}
        return agent.replace(actor_train_state=train_step(agent.actor_train_state), **changes), {"loss": 7}

    agent = Agent(
        actor=SimpleNamespace(infer_sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
                              train_config=SimpleNamespace(trainable_filter=trainable)),
        actor_train_state=state, _infer_cache=None, _update_jit=update_jit,
        **{name: SimpleNamespace(params=jnp.array([value], dtype=jnp.float32))
           for name, value in (("batch_encoder", 1.000123), ("edit_actor", 2.000123),
                               ("target_critic", 3.000123))},
    ).cache_infer_params()
    assert agent.actor_train_state.opt_state is state.opt_state
    assert agent._infer_cache["actor_train_state"].opt_state == ()
    assert_same_tree(agent._infer_cache["actor_train_state"].params, params)
    frozen = agent._infer_cache["actor_train_state"].params["backbone"].value

    for _ in range(3):
        previous = agent._infer_cache
        agent, info = agent.update(agent, "critic", 1, "actor")
        cached = agent._infer_cache["actor_train_state"]
        assert info == {"loss": 7}
        assert cached.opt_state == ()
        assert jax.tree.leaves(agent.actor_train_state.opt_state)
        assert_same_tree(cached.params, agent.actor_train_state.params)
        np.testing.assert_array_equal(cached.step, agent.actor_train_state.step)
        assert cached.params["backbone"].value is frozen
        assert not np.array_equal(cached.params["adapter"].value,
                                  previous["actor_train_state"].params["adapter"].value)
        for name in ("batch_encoder", "edit_actor", "target_critic"):
            assert_same_tree(agent._infer_cache[name + "_params"], getattr(agent, name).params)
            assert not np.array_equal(agent._infer_cache[name + "_params"], previous[name + "_params"])

    # Loading different base weights must rebuild without the previous cache.
    restored = agent.actor_train_state.replace(params=nnx.State.merge(
        agent.actor_train_state.params,
        nnx.State({"backbone": nnx.Param(jnp.array([4, 5], dtype=jnp.bfloat16)).to_state()}),
    ))
    rebuilt = agent.replace(actor_train_state=restored).cache_infer_params()
    assert_same_tree(rebuilt._infer_cache["actor_train_state"].params, restored.params)
