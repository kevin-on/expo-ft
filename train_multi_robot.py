"""EXPO-FT on parallel robots: collect complete episodes, then update one learner."""
from contextlib import ExitStack

from absl import app, flags

from expo_ft.training import cli
from expo_ft.training.collection import create_dashboard, open_collection, restore_dashboard
from expo_ft.training.learner import finish_round, insert_episodes, open_learner, update_round

FLAGS = flags.FLAGS


def parse_flags(argv):
    cli.define_common_flags()
    cli.define_rollout_flags()
    cli.define_learner_flags()
    flags.adopt_module_key_flags(cli)
    return cli.parse_flags(argv)


def training_rounds(args, agent, policy, batches, collection, state, replicated_sharding):
    """Yield only at complete round boundaries; callers handle logs and persistence."""
    dashboard = collection.dashboard
    if state["steps"] < args.max_steps:
        collection.start_resets()
    while state["steps"] < args.max_steps:
        episodes, rng = collection.collect(state["round"] + 1, policy, agent.rng)
        agent = agent.replace(rng=rng)
        steps = state["steps"] + insert_episodes(batches, episodes)
        if steps < args.max_steps:
            collection.start_resets()
        agent, state, metrics = update_round(
            args, agent, batches, episodes, state, steps, replicated_sharding, collection.before_update)
        if metrics["updates"]:
            policy = policy.replace_params(agent.policy_params())
        if dashboard:
            if metrics["updates"]:
                dashboard.policy_step = steps
            dashboard.phase = "Saving round"
        yield agent, episodes, state, metrics
        if dashboard:
            dashboard.phase = "Waiting for resets"


def main(_):
    from expo_ft.agents.alg.expo import EXPOPolicy
    from expo_ft.utils.train_utils import init_logging

    init_logging()
    args = FLAGS
    dashboard = create_dashboard(args)

    def on_episode(slot, episode):
        dashboard.robots[slot].record_episode(episode)

    with ExitStack() as stack:
        agent, batches, state, replicated_sharding, views, records_dir, manager = open_learner(
            args, stack, on_episode if dashboard else None)
        if dashboard and args.resume:
            restore_dashboard(dashboard, state, agent)
        with open_collection(args, dashboard, views, state["round"]) as collection:
            for agent, episodes, state, metrics in training_rounds(
                    args, agent, EXPOPolicy.from_learner(agent), batches, collection, state, replicated_sharding):
                finish_round(args, manager, agent, batches, episodes, state, metrics, records_dir)


if __name__ == "__main__":
    app.run(main, flags_parser=parse_flags)
