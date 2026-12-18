"""Operations shared by EXPO training and rollout inference."""
from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=('critic_fn', 'num_min_qs'))
def compute_q(critic_fn, critic_params, observations, actions, states, num_min_qs=None):
    q_values = critic_fn({'params': critic_params}, observations, actions, p=states, sample_num=num_min_qs)
    q_values = q_values.min(axis=0)
    return q_values


@partial(jax.jit, static_argnames=('encoder_fn', 'stop_gradient'))
def batch_encode(encoder_fn, encoder_params, observations, stop_gradient=False):
    encoded = encoder_fn({'params': encoder_params}, observations, stop_gradient=stop_gradient)
    return encoded


@partial(jax.jit, static_argnames="apply_fn")
def _sample_actions(rng, apply_fn, params, observations: jnp.ndarray, states, actions) -> jnp.ndarray:
    key, rng = jax.random.split(rng)
    dist = apply_fn({"params": params}, observations, actions=actions, p=states)
    return dist.sample(seed=key), rng


def scale_edit(edit, scale, xyzg, action_dim, replan_steps):
    edit = edit * scale
    if not xyzg:
        return edit
    mask = jnp.ones(action_dim).at[3:6].set(0.0)
    return edit * jnp.tile(mask, replan_steps)


def sample_edit(key, apply_fn, params, encoded_obs, states, base_actions, scale, xyzg, action_dim, replan_steps):
    samples, rng = _sample_actions(key, apply_fn, params, encoded_obs, states, base_actions)
    edit = scale_edit(samples, scale, xyzg, action_dim, replan_steps)
    return edit + base_actions, edit, rng
