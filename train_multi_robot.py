"""EXPO-FT on parallel robots: collect complete episodes, then update one learner."""
from contextlib import ExitStack

from absl import app, flags
from ml_collections import config_flags

from expo_ft.training.collection import create_dashboard, open_collection, restore_dashboard
from expo_ft.training.learner import finish_round, insert_episodes, open_learner, update_round

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "configs/model/multi_robot_pi_config.py", "EXPO-FT model config.", lock_config=False)
config_flags.DEFINE_config_file("config_task", "configs/task/pick.py", "Shared task config.", lock_config=False)
flags.DEFINE_string("dataset_path", None, "One demonstration dataset for the first selected buffer or the offline mixer.")
flags.DEFINE_multi_string("robot_dataset_path", [], "One model-frame demo dataset per robot, in robot_ids order.")
flags.DEFINE_string("run_name", None, "Run directory name.", required=True)
flags.DEFINE_string("output_dir", "logs", "Run directory parent.")
flags.DEFINE_string("project_name", "expo-ft", "WandB project; WANDB_MODE=disabled disables upload.")
flags.DEFINE_multi_integer("robot_ids", [0, 1], "Ordered physical robot IDs: --robot_ids 0, 1, or 0 1.",
                           lower_bound=0, upper_bound=1)
flags.register_validator("robot_ids", lambda ids: bool(ids) and len(ids) == len(set(ids)),
                         message="robot_ids must be nonempty and unique")
flags.DEFINE_string("client_host", "0.0.0.0", "Listen address.")
flags.DEFINE_integer("client_port", 8102, "Robot i connects to client_port + i.")
flags.DEFINE_float("rpc_timeout", 300.0, "Timeout for connecting or receiving a robot response.")
flags.DEFINE_integer("replan_steps", 8, "Executed actions per policy chunk.")
flags.DEFINE_integer("num_updates", 3, "agent.update calls per eligible ROUND, independent of robot count; zero disables updates.")
flags.DEFINE_integer("warmup_episodes", 10, "Completed episodes per robot before updates, including the current round.")
flags.DEFINE_integer("max_steps", 500_000, "Total online replay transitions; finish the round that reaches this limit.")
flags.DEFINE_integer("replay_capacity", None, "Transitions per robot, including seeded demonstrations.", required=True)
flags.DEFINE_integer("batch_size", 64, "Global minibatch size.")
flags.DEFINE_integer("utd_ratio", 20, "Critic minibatches inside each agent.update call.")
flags.DEFINE_float("offline_ratio", 0.0, "Offline sampling fraction; zero seeds demos once into online replay.")
flags.DEFINE_integer("num_data", 0, "Maximum demo episodes per dataset path; zero loads all.")
flags.DEFINE_integer("seed", 42, "Initial RNG seed.")
flags.DEFINE_integer("fsdp_devices", 1, "FSDP devices within this single process.")
flags.DEFINE_integer("checkpoint_interval", 10_000, "Save when a completed round crosses N total transitions, and at the end; zero saves only at the end.")
flags.DEFINE_boolean("resume", False, "Resume the latest completed checkpoint in this run.")
flags.DEFINE_boolean("rollout_dashboard", False, "Show interactive training controls in the terminal.")
flags.DEFINE_enum("rollout_mode", "auto", ["auto", "manual"], "Initial rollout mode. Manual requires --rollout_dashboard.")
flags.DEFINE_string("rollout_log", None, "Log file when using the dashboard (default: RUN_DIR/rollout.log).")


def parse_flags(argv):
    """Accept eval-style ID lists while preserving absl/config-file overrides."""
    expanded = []
    reading_ids = False
    for arg in argv:
        if arg.startswith("--"):
            reading_ids = arg.split("=", 1)[0] == "--robot_ids"
        elif reading_ids and expanded[-1] != "--robot_ids":
            arg = f"--robot_ids={arg}"
        expanded.append(arg)
    return app.parse_flags_with_usage(expanded)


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
