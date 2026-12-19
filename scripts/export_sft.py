"""Export an Orbax SFT step to a separate compact archive for eval and online FT."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from expo_ft.eval import checkpoint


def export_sft(source, archive):
    source = source.absolute()
    if source.parent.name != 'checkpoints' or not source.name.isdecimal():
        raise ValueError('Expected RUN/checkpoints/STEP')
    run = checkpoint.identifier(source.parent.parent.name)
    relative = f'sft/{run}/checkpoints/{source.name}'
    if (archive / relative).resolve() == source.resolve():
        raise ValueError('Choose a separate compact archive to preserve the original SFT')
    with TemporaryDirectory() as temp:
        view = Path(temp)
        shutil.copytree(source / 'assets', view / 'assets')
        (view / 'params').symlink_to(source / 'params', target_is_directory=True)
        path = view / 'assets/config.json'
        record = json.loads(path.read_text())
        if 'version' not in record:
            # export() calls OpenPI restore(), which replays config_args and
            # requires exact equality with resolved before loading any weights.
            record['version'] = 2
            path.write_text(json.dumps(record, indent=2) + '\n')
        packet = checkpoint.export(view, 'sft', checkpoint_path=relative, training_run_id=run)
        try:
            return checkpoint.save(packet, archive)
        finally:
            packet.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original SFT RUN/checkpoints/STEP directory')
    parser.add_argument('archive', type=Path, help='Output root containing sft/RUN/checkpoints/STEP')
    args = parser.parse_args()
    print(export_sft(args.source, args.archive))
