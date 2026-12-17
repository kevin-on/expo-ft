import logging
import pathlib
from datetime import datetime

import imageio


def save_episode_video(frames, video_dir, ep_count, fps=30, quality=8, prefix="raw", *, episode_dir=False):
    """Save buffered raw frames to disk. Call when episode ends."""
    if not video_dir or not frames:
        return
    if episode_dir:
        out_path = pathlib.Path(video_dir) / f"{prefix}.mp4"
    else:
        ts = datetime.now().strftime("%m%d_%H%M%S")
        out_path = pathlib.Path(video_dir) / f"{prefix}_{ts}_train_ep{ep_count:06d}.mp4"
    try:
        if not episode_dir:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(str(out_path), frames, fps=fps, quality=quality, codec="libx264",
                         macro_block_size=1, output_params=["-threads", "2"])
        logging.getLogger(__name__).info("Saved raw video to %s", out_path)
    except Exception as e:
        logging.getLogger(__name__).warning("Failed to save raw video: %s", e)
