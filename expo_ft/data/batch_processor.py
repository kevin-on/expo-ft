"""Sample and mix critic and actor batches from initialized replay buffers."""
from collections import deque

import jax
import numpy as np

from expo_ft.data.replay_buffer import PiReplayBuffer
from expo_ft.utils.train_utils import clear_batch, combine_batches


def _batches(sample, batch_size, queue_size, **kwargs):
    """A queue of one draws on demand, with no pending samples across updates."""
    queue = deque()
    while True:
        while len(queue) < queue_size:
            queue.append(sample(batch_size, **kwargs))
        yield queue.popleft()


class BatchProcessor:
    def __init__(
        self,
        replay_buffers: list[PiReplayBuffer],
        offline_replay_buffer: PiReplayBuffer | None,
        data_sharding,
        batch_size: int,
        utd_ratio: int,
        offline_ratio: float,
        actor_success_only: bool,
        *,
        round_based: bool,
        use_dagger_hil_sampling: bool = False,
    ):
        self.replay_buffers = replay_buffers
        self.offline_replay_buffer = offline_replay_buffer
        if data_sharding is None:
            data_sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)), jax.sharding.PartitionSpec("B"))
        self.data_sharding = data_sharding
        self.batch_size = batch_size
        self.actor_success_only = actor_success_only

        # BC and RTC draw both batches from replay, with HIL chunks for the actor.
        if use_dagger_hil_sampling:
            offline_ratio = 0
        self.offline_ratio = offline_ratio
        if round_based:
            # One-robot rounds also checkpoint the allocation RNG.
            self.robot_rng = np.random.default_rng(replay_buffers[0]._seed)
            self._robot_batches = {}
            self._sample_online = self._sample_robots
            queue_size = 1
        else:
            buffer, = replay_buffers
            self._sample_online = buffer.sample
            queue_size = 3

        rows = batch_size * utd_ratio
        self.replay_iterator = self.offline_iterator = self.hil_iterator = None
        # Streaming updates also draw and shuffle a zero-row online part at ratio 1.
        if offline_ratio < 1 or not round_based:
            self.replay_iterator = _batches(self._sample_online, int(rows * (1 - offline_ratio)), queue_size)
        if offline_ratio > 0:
            self.offline_iterator = _batches(offline_replay_buffer.sample, int(rows * offline_ratio), queue_size)
        if use_dagger_hil_sampling:
            self.hil_iterator = _batches(replay_buffers[0].sample, batch_size, queue_size=3, hil_only=True)

    def next_batch(self, combine_rng):
        """Return (critic_batch, actor_batch, new_rng) for one update step."""
        if self.offline_iterator is None:
            batch = next(self.replay_iterator)
        elif self.replay_iterator is None:
            batch = next(self.offline_iterator)
        else:
            online = next(self.replay_iterator)
            offline = next(self.offline_iterator)
            shuffle_key, combine_rng = jax.random.split(combine_rng)
            batch = combine_batches(online, offline, rng=shuffle_key)
            clear_batch(online)
            clear_batch(offline)
        batch = self._shard(batch)

        actor_batch = None
        if self.hil_iterator is not None:
            actor_batch = next(self.hil_iterator)
        elif self.actor_success_only:
            actor_batch = self._sample_success_actor_batch(combine_rng)
            if actor_batch is not None:
                combine_rng = jax.random.split(combine_rng)[0]
        if actor_batch is not None:
            actor_batch = self._shard(actor_batch)
        return batch, actor_batch, combine_rng

    def _shard(self, batch):
        sharded = jax.tree.map(lambda x: jax.make_array_from_process_local_data(self.data_sharding, x), batch)
        clear_batch(batch)
        return sharded

    def _sample_robots(self, batch_size, *, success_only=False):
        """Draw uniformly over eligible starts, but construct each window on its own robot."""
        counts = np.array([b.num_eligible(success_only=success_only) for b in self.replay_buffers])
        total = counts.sum()
        if not total or not batch_size:
            if success_only:
                return None
            raise ValueError("No eligible robot replay samples available")
        allocation = self.robot_rng.multinomial(batch_size, counts / total)
        template = self.replay_buffers[0]
        if batch_size not in self._robot_batches:
            self._robot_batches[batch_size] = template.allocate_sample_batch(batch_size)
        batch = self._robot_batches[batch_size]
        start = 0
        for buffer, n in zip(self.replay_buffers, allocation):
            if n:
                end = start + int(n)
                buffer.sample_jax(int(n), success_only=success_only,
                                  out={key: value[start:end] for key, value in batch.items()})
                start = end

        # Advanced indexing also detaches this batch from the reusable host storage.
        order = self.robot_rng.permutation(batch_size)
        return template.convert_to_openpi_format({k: v[order] for k, v in batch.items()})

    def _sample_success_actor_batch(self, rng):
        offline_size = int(self.batch_size * self.offline_ratio)
        online = self._sample_online(self.batch_size - offline_size, success_only=True)
        if self.offline_ratio == 0:
            return online

        if online is not None:
            offline = self.offline_replay_buffer.sample(offline_size, success_only=True)
            if offline is not None:
                shuffle_key, _ = jax.random.split(rng)
                return combine_batches(online, offline, rng=shuffle_key)

        return self.offline_replay_buffer.sample(self.batch_size, success_only=True)
