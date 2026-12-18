"""Immutable EXPO inference snapshot. The caller owns the sampling RNG."""
from typing import Any, Callable

from flax import nnx, struct
import jax
import jax.numpy as jnp

from expo_ft.agents.alg.batch_utils import extract_critic_fields
from expo_ft.networks import subsample_image_ensemble
from .ops import batch_encode, compute_q, sample_edit


class EXPOPolicy(struct.PyTreeNode):
    actor: Any = struct.field(pytree_node=False)
    actor_state: Any
    encode: Callable = struct.field(pytree_node=False)
    edit: Callable = struct.field(pytree_node=False)
    score: Callable = struct.field(pytree_node=False)
    batch_encoder: Any
    edit_actor: Any
    target_critic: Any
    N: int = struct.field(pytree_node=False)
    n_edit_samples: int = struct.field(pytree_node=False)
    edit_scale: float = struct.field(pytree_node=False)
    edit_action_xyzg: bool = struct.field(pytree_node=False)
    num_qs: int = struct.field(pytree_node=False)
    num_min_qs: int | None = struct.field(pytree_node=False)
    action_dim: int = struct.field(pytree_node=False)
    state_dim: int = struct.field(pytree_node=False)
    replan_steps: int = struct.field(pytree_node=False)
    action_horizon: int = struct.field(pytree_node=False)
    resize_size: int | None = struct.field(pytree_node=False)
    freeze_encoder: bool = struct.field(pytree_node=False)
    critic_camera_keys: tuple = struct.field(pytree_node=False)

    @classmethod
    def from_learner(cls, learner):
        state = learner.actor_train_state.replace(opt_state=(), ema_params=None)
        policy = cls(
            actor=learner.actor, actor_state=state,
            encode=learner.batch_encoder.apply_fn, batch_encoder=learner.batch_encoder.params,
            edit=learner.edit_actor.apply_fn, edit_actor=learner.edit_actor.params,
            score=learner.target_critic.apply_fn, target_critic=learner.target_critic.params,
            N=learner.N, n_edit_samples=learner.n_edit_samples, edit_scale=learner.edit_scale,
            edit_action_xyzg=learner.edit_action_xyzg, num_qs=learner.num_qs, num_min_qs=learner.num_min_qs,
            action_dim=learner.action_dim, state_dim=learner.state_dim, replan_steps=learner.replan_steps,
            action_horizon=learner.action_horizon, resize_size=learner.resize_size,
            freeze_encoder=learner.freeze_encoder, critic_camera_keys=learner.critic_camera_keys,
        )
        return jax.device_put(policy, learner.actor.infer_sharding)

    def replace_params(self, params):
        params = jax.device_put(params, self.actor.infer_sharding)
        actor = nnx.State.merge(self.actor_state.params, params["actor"])
        return self.replace(actor_state=self.actor_state.replace(params=actor),
                            batch_encoder=params["batch_encoder"], edit_actor=params["edit_actor"],
                            target_critic=params["target_critic"])

    def sample_actions(self, observations, rng, only_base_actions=False):
        rng = jax.device_put(rng, self.actor.infer_sharding)

        transformed_inputs = self.actor.process_raw_inputs(observations, self.action_dim, self.resize_size)
        transformed_inputs = extract_critic_fields(transformed_inputs, self.actor.model_config.action_dim, self.state_dim, self.critic_camera_keys)

        key, rng = jax.random.split(rng)
        transformed_actions, sample_time = self.actor.sample_actions(
            transformed_inputs,
            train_state=self.actor_state,
            rng=key,
            train=False,
            num_samples=self.N,
        )
        raw_actions = self.actor.process_transformed_outputs(transformed_actions)

        if only_base_actions:
            action = raw_actions[0].reshape(self.action_horizon, self.action_dim)
            sample_info = {"sample_time": sample_time, "selected_action_type": "main"}
            return jnp.array(action), rng, sample_info

        transformed_full = transformed_actions  # (N, action_horizon, action_dim)
        transformed_actions = transformed_full[:, :self.replan_steps, :].reshape(self.N, self.action_dim * self.replan_steps)

        critic_transformed_obs = transformed_inputs["critic_obs"]
        transformed_states = transformed_inputs["critic_states"]

        if self.freeze_encoder:
            critic_transformed_obs = critic_transformed_obs.repeat(self.N, axis=0)
            transformed_states = transformed_states.repeat(self.N, axis=0)

        critic_encoded_obs = batch_encode(self.encode, self.batch_encoder, critic_transformed_obs[:1], stop_gradient=True)
        critic_encoded_obs = critic_encoded_obs.repeat(self.N, axis=0)

        if self.N > 1:
            key, rng = jax.random.split(rng)
            target_params = subsample_image_ensemble(
                key, self.target_critic, self.num_min_qs, self.num_qs
            )

            if self.n_edit_samples > 0:
                key, rng = jax.random.split(rng, 2)

                critic_encoded_obs = jnp.concatenate([critic_encoded_obs, jnp.expand_dims(critic_encoded_obs[0], axis = 0).repeat(self.n_edit_samples, axis = 0)], axis=0)
                transformed_states = jnp.concatenate([transformed_states, jnp.expand_dims(transformed_states[0], axis = 0).repeat(self.n_edit_samples, axis = 0)], axis=0)

                r_observations = jnp.repeat(jnp.expand_dims(critic_encoded_obs[0], axis = 0), self.n_edit_samples, axis=0)
                r_states = jnp.repeat(jnp.expand_dims(transformed_states[0], axis = 0), self.n_edit_samples, axis=0)
                base_actions = transformed_actions.copy()[:self.n_edit_samples]

                r_samples, _, rng = sample_edit(
                    key, self.edit, self.edit_actor, r_observations, r_states, base_actions,
                    self.edit_scale, self.edit_action_xyzg, self.action_dim, self.replan_steps)
                transformed_actions = jnp.concatenate([base_actions, r_samples], axis=0)

                r_modified = r_samples.reshape(self.n_edit_samples, self.replan_steps, self.action_dim)
                full_r_modified = transformed_full[:self.n_edit_samples].at[:, :self.replan_steps, :].set(r_modified)
                raw_r_samples = self.actor.process_transformed_outputs(full_r_modified)
                raw_actions = jnp.concatenate([raw_actions, raw_r_samples], axis=0)

            qs = compute_q(self.score, target_params, critic_encoded_obs, transformed_actions, transformed_states, self.num_min_qs)

            idx = jnp.argmax(qs)

            action = raw_actions[idx]
        else:
            action = raw_actions[0]
            idx = 0

        action = action.reshape(self.action_horizon, self.action_dim)
        rng, _ = jax.random.split(rng, 2)
        sample_info = {"sample_time": sample_time}
        return jnp.array(action), rng, sample_info


class EXPOSampler(struct.PyTreeNode):
    """The stateful sampling interface used by async training and single-robot evaluation."""
    policy: EXPOPolicy
    rng: jax.Array

    def sample_actions(self, observations, *, only_base_actions=False):
        actions, rng, info = self.policy.sample_actions(observations, self.rng, only_base_actions=only_base_actions)
        return actions, self.replace(rng=rng), info
