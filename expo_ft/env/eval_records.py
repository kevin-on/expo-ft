"""Shared eval result persistence, including removal of a completed attempt."""
import json
from pathlib import Path
import queue


class EvaluationLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.touch(exist_ok=False)
        self.rows = []

    def drain(self, results):
        while True:
            try:
                row = results.get_nowait()
            except queue.Empty:
                return
            if row.get('discarded'):
                kept = [r for r in self.rows if (r['robot'], r['episode']) != (row['robot'], row['episode'])]
                if len(kept) != len(self.rows)-1:
                    raise RuntimeError('Discarded episode missing from evaluation log')
                temporary = self.path.with_suffix('.jsonl.tmp')
                temporary.write_text(''.join(json.dumps(r)+'\n' for r in kept))
                temporary.replace(self.path)
                self.rows = kept
            else:
                with self.path.open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                self.rows.append(row)
