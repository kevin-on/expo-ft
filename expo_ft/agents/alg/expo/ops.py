"""Operations shared by EXPO training and rollout inference."""
from functools import partial

import jax
import jax.numpy as jnp

from expo_ft.distributions import TanhNormal
from expo_ft.networks import (
    MLP,
    Ensemble,
    MLPResNetV2,
    StateActionValue,
    PixelMultiplexer,
    PixelEditMultiplexer,
    BatchEncoder,
)
from expo_ft.networks.encoders import ResNetV2Encoder


def init_networks(seed, observations, states, full_action_dim, num_qs=2, *,
                  hidden_dims=(256, 256), critic_dropout_rate=None, critic_layer_norm=False,
                  use_pnorm=False, use_critic_resnet=False, actor_drop=None, include_state=True,
                  latent_dim_image=50, latent_dim_state=50, encoder_stage_sizes=(2, 2, 2, 2),
                  encoder_num_filters=64, pixel_keys=("pixels",), depth_keys=(), **kwargs):
    """Initialize the same encoder, edit actor and critic without any optimizer state."""
    rng = jax.random.PRNGKey(seed)
    rng, actor_key, critic_key, temp_key = jax.random.split(rng, 4)
    rng, encoder_key = jax.random.split(rng, 2)

    encoder_cls = partial(
        ResNetV2Encoder,
        stage_sizes=encoder_stage_sizes,
        num_filters=encoder_num_filters,
    )

    batch_encoder_def = BatchEncoder(
        encoder_cls=encoder_cls,
        latent_dim=latent_dim_image,
        pixel_keys=pixel_keys,
        depth_keys=depth_keys,
    )

    batch_encoder_params = batch_encoder_def.init(encoder_key, observations)["params"]

    critic_observations = jnp.ones((1, latent_dim_image))
    critic_actions = jnp.zeros((1, full_action_dim))
    critic_states = jnp.expand_dims(states, axis=0)
    edit_actor_base_cls = partial(
        MLP, hidden_dims=hidden_dims, dropout_rate=actor_drop, activate_final=True, use_pnorm=use_pnorm
    )
    edit_actor_cls = TanhNormal(edit_actor_base_cls, full_action_dim)
    edit_actor_def = PixelEditMultiplexer(
        network_cls=edit_actor_cls,
        latent_dim=latent_dim_state,
        include_state=include_state,
    )
    edit_actor_params = edit_actor_def.init(
        actor_key, critic_observations, actions=jnp.ones((1, full_action_dim)), p=critic_states)["params"]

    if use_critic_resnet:
        critic_base_cls = partial(
            MLPResNetV2,
            num_blocks=1,
        )
    else:
        critic_base_cls = partial(
            MLP,
            hidden_dims=hidden_dims,
            activate_final=True,
            dropout_rate=critic_dropout_rate,
            use_layer_norm=critic_layer_norm,
            use_pnorm=use_pnorm,
        )

    critic_cls = partial(StateActionValue, base_cls=critic_base_cls)
    critic_cls = partial(Ensemble, net_cls=critic_cls, num=num_qs)
    critic_def = PixelMultiplexer(
        network_cls=critic_cls,
        latent_dim=latent_dim_state,
        include_state=include_state,
    )
    critic_params = critic_def.init(critic_key, critic_observations, critic_actions, p=critic_states)["params"]
    return (rng, temp_key, (batch_encoder_def, batch_encoder_params),
            (edit_actor_def, edit_actor_params), (critic_def, critic_params))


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
