"""Shared CLI for synchronous EXPO-FT. Register only the flags each process owns."""
from absl import app, flags
from ml_collections import config_flags


def define_common_flags():
    config_flags.DEFINE_config_file("config", "configs/model/multi_robot_pi_config.py", "EXPO-FT model config.", lock_config=False)
    config_flags.DEFINE_config_file("config_task", "configs/task/pick.py", "Shared task config.", lock_config=False)
    flags.DEFINE_string("base_params", None, "Local Pi0.5 base params/ for a compact SFT checkpoint.")
    flags.DEFINE_string("run_name", None, "Run directory name.", required=True)
    flags.DEFINE_string("output_dir", "logs", "Run directory parent.")
    flags.DEFINE_multi_integer("robot_ids", [0, 1], "Ordered physical robot IDs: --robot_ids 0, 1, or 0 1.",
                               lower_bound=0, upper_bound=1)
    flags.register_validator("robot_ids", lambda ids: bool(ids) and len(ids) == len(set(ids)),
                             message="robot_ids must be nonempty and unique")
    flags.DEFINE_integer("replan_steps", 8, "Executed actions per policy chunk.")
    flags.DEFINE_integer("seed", 42, "Initial RNG seed.")


def define_rollout_flags():
    flags.DEFINE_string("client_host", "0.0.0.0", "Listen address.")
    flags.DEFINE_integer("client_port", 8102, "Robot i connects to client_port + i.")
    flags.DEFINE_float("rpc_timeout", 300.0, "Timeout for connecting or receiving a robot response.")
    flags.register_validator("rpc_timeout", lambda t: t > 0, message="Require positive rpc_timeout")
    flags.DEFINE_boolean("rollout_dashboard", False, "Show interactive training controls in the terminal.")
    flags.DEFINE_enum("rollout_mode", "auto", ["auto", "manual"], "Initial rollout mode. Manual requires --rollout_dashboard.")
    flags.DEFINE_string("rollout_log", None, "Log file when using the dashboard (default: RUN_DIR/rollout.log).")


def define_learner_flags():
    flags.DEFINE_string("dataset_path", None, "One demonstration dataset for the first selected buffer or the offline mixer.")
    flags.DEFINE_multi_string("robot_dataset_path", [], "One model-frame demo dataset per robot, in robot_ids order.")
    flags.DEFINE_string("project_name", "expo-ft", "WandB project; WANDB_MODE=disabled disables upload.")
    flags.DEFINE_integer("num_updates", 3, "agent.update calls per eligible ROUND, independent of robot count; zero disables updates.")
    flags.DEFINE_integer("warmup_episodes", 10, "Completed episodes per robot before updates, including the current round.")
    flags.DEFINE_integer("max_steps", 500_000, "Total online replay transitions; finish the round that reaches this limit.")
    flags.DEFINE_integer("replay_capacity", None, "Transitions per robot, including seeded demonstrations.", required=True)
    flags.DEFINE_integer("batch_size", 64, "Global minibatch size.")
    flags.DEFINE_integer("utd_ratio", 20, "Critic minibatches inside each agent.update call.")
    flags.DEFINE_float("offline_ratio", 0.0, "Offline sampling fraction; zero seeds demos once into online replay.")
    flags.DEFINE_integer("num_data", 0, "Maximum demo episodes per dataset path; zero loads all.")
    flags.DEFINE_integer("fsdp_devices", 1, "FSDP devices within this single process.")
    flags.DEFINE_integer("checkpoint_interval", 10_000, "Save when a completed round crosses N total transitions, and at the end; zero saves only at the end.")
    flags.DEFINE_boolean("resume", False, "Resume the latest completed checkpoint in this run.")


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
