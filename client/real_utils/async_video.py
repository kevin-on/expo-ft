"""One background video preparation/encoder worker, with bounded ownership."""

from concurrent.futures import ThreadPoolExecutor
import logging
import time


class EpisodeVideoWriter:
    """Own completed episode buffers until saved; never access cameras or robots.

    At most one completed episode is retained by this writer. If encoding falls
    behind an entire rollout/update cycle, the next submission waits instead of
    allowing full-resolution frame buffers to accumulate without a bound.
    """

    def __init__(self, save_video, prepare_frame=None):
        self._save_video = save_video
        self._prepare_frame = prepare_frame
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-video")
        self._pending = None
        self._closed = False

    def submit(self, videos, video_dir, episode):
        """Take ownership of [(prefix, frame_list), ...]; caller must not mutate them."""
        if self._closed:
            raise RuntimeError("Video writer is closed")
        if self._pending is not None:
            if not self._pending.done():
                logging.getLogger(__name__).warning(
                    "Video encoder backlog: waiting for previous episode before queueing %d", episode
                )
            self._pending.result()
        self._pending = self._executor.submit(self._save, videos, video_dir, episode)
        return self._pending

    def _save(self, videos, video_dir, episode):
        started = time.monotonic()
        paths = []
        for prefix, frames in videos:
            try:
                if self._prepare_frame is not None:
                    prepared_at = time.monotonic()
                    # Replace source frames one at a time, avoiding a second
                    # full-episode list of prepared images alongside the raw ones.
                    for index, frame in enumerate(frames):
                        frames[index] = self._prepare_frame(prefix, frame)
                    logging.getLogger(__name__).info(
                        "VIDEO_PREPARE_FINISHED episode=%d prefix=%s elapsed_seconds=%.3f",
                        episode, prefix, time.monotonic() - prepared_at,
                    )
                path = self._save_video(frames, video_dir, episode, prefix=prefix)
                if path is not None:
                    paths.append(path)
            except Exception:
                # Match synchronous video's nonfatal logging; still attempt other views.
                logging.getLogger(__name__).exception(
                    "Background video save failed: episode=%d prefix=%s", episode, prefix
                )
        logging.getLogger(__name__).info(
            "VIDEO_SAVE_FINISHED episode=%d elapsed_seconds=%.3f", episode, time.monotonic() - started
        )
        return paths

    def close(self):
        """Drain queued encoding on normal disconnect/shutdown. Idempotent."""
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=True)
