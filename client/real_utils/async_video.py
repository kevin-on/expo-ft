"""One encoder worker owns at most one completed episode's native camera frames."""
from concurrent.futures import ThreadPoolExecutor
import logging

import cv2

from client.real_utils.vis_utils import save_episode_video


class EpisodeVideoWriter:
    def __init__(self, fps):
        self._fps = fps
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-video")
        self._pending = None

    def submit(self, videos, video_dir, episode, *, episode_dir=False):
        # Backpressure bounds completed episodes if encoding falls behind.
        self.wait()
        self._pending = self._executor.submit(self._save, videos, video_dir, episode, episode_dir)

    def wait(self):
        if self._pending is not None:
            self._pending.result()

    def _save(self, videos, video_dir, episode, episode_dir):
        for view, frames in videos.items():
            if not frames:
                continue
            try:
                for i, frame in enumerate(frames):
                    frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB if frame.shape[-1] == 4 else cv2.COLOR_BGR2RGB)
                save_episode_video(frames, video_dir, episode, fps=self._fps, prefix=view, episode_dir=episode_dir)
            except Exception:
                logging.getLogger(__name__).exception("Video save failed: episode=%s view=%s", episode, view)

    def close(self):
        self._executor.shutdown(wait=True)
