"""Start one EXPO-FT learner or rollout worker on a dedicated nodelink socket."""
from functools import partial
import sys

from absl import app, flags

from expo_ft.training import cli


def main(role, argv):
    if len(argv) != 1:
        raise app.UsageError(f"Unexpected arguments: {argv[1:]}")

    from nodelink import Client

    from expo_ft.split.runner import run_learner, run_rollout_worker
    from expo_ft.utils.train_utils import init_logging

    class Link(Client):
        def recv_bytes(self):
            message = self.receive()
            if message["kind"] != "bytes":
                raise ValueError("Expected a byte message from the training peer")
            return message["data"]

    init_logging()
    args = flags.FLAGS
    with Link(socket=args.link_socket, timeout=args.link_timeout) as link:
        run = {"learner": run_learner, "rollout": run_rollout_worker}[role]
        run(args, link, args.session_id)


if __name__ == "__main__":
    role = sys.argv.pop(1) if len(sys.argv) > 1 else None
    if role == "learner":
        cli.define_learner_flags()
    elif role == "rollout":
        cli.define_rollout_flags()
    else:
        raise SystemExit("Usage: python -m scripts.split.run_nodelink {learner|rollout} [flags]")
    cli.define_common_flags()
    flags.adopt_module_key_flags(cli)
    flags.DEFINE_string("session_id", None, "Fresh ID shared by both workers for this launch.", required=True)
    flags.DEFINE_string("link_socket", None, "Local nodelink daemon socket.", required=True)
    flags.DEFINE_float("link_timeout", 3600, "Seconds per send or receive, including idle waits. "
                       "Set transfer_timeout at least this high on both daemons.")
    flags.register_validator("link_timeout", lambda t: t > 0, message="Require positive link_timeout")
    app.run(partial(main, role), flags_parser=cli.parse_flags)
