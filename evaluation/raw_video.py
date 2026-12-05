"""Prepare reference video inputs for the generation and metric scripts."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from common import (
    VIDEO_EXTENSIONS,
    Sample,
    atomic_json_dump,
    first_frame_mask_path,
    gt_track_stem,
    pred_track_stem,
)
from long_common import historical_gt_track_stem, processed_mask_dir


FRAME_SIZE = (512, 320)


@dataclass(frozen=True)
class PreparedClip:
    source: Path
    sample: Sample
    source_size: tuple[int, int]
    first_frame: Path
    mask: Path


def discover_videos(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    videos = sorted(
        file for file in path.rglob("*")
        if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise ValueError(f"No supported videos found in {path}")
    return videos


def prepare_video(source, dataset_root, *, is_long, start_frame, prompt, clip_id="clip"):
    requested_frames = 801 if is_long else 81
    if start_frame < 0:
        raise ValueError("--start-frame must be non-negative")

    reader = imageio_ffmpeg.read_frames(str(source))
    try:
        metadata = next(reader)
        fps = float(metadata["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot determine the frame rate of {source}")
        source_size = tuple(metadata["size"])
        selected = islice(reader, start_frame, start_frame + requested_frames)
        if source_size == FRAME_SIZE:
            frames = list(selected)
        else:
            frames = [
                Image.frombytes("RGB", source_size, frame)
                .resize(FRAME_SIZE, Image.Resampling.BICUBIC).tobytes()
                for frame in selected
            ]
    finally:
        reader.close()

    if len(frames) < requested_frames:
        raise ValueError(
            f"{source} has only {len(frames)} frames from frame {start_frame}; "
            f"{requested_frames} required."
        )
    stem = f"{clip_id}_{start_frame:09d}_{start_frame + requested_frames - 1:09d}"
    video = Path("input/videos") / f"{stem}.mp4"
    track_path = historical_gt_track_stem if is_long else gt_track_stem
    tool_stem = track_path(Path(), Sample(video.as_posix(), ""), "tool")
    sample = Sample(video.as_posix(), tool_stem.as_posix(), prompt, fps=fps, frames=requested_frames)
    video_path = dataset_root / video
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(video_path), FRAME_SIZE, fps=fps, codec="libx264rgb", pix_fmt_out="rgb24",
        macro_block_size=1, quality=None, output_params=["-crf", "0", "-preset", "ultrafast"],
    )
    try:
        writer.send(None)
        for frame in frames:
            writer.send(frame)
    finally:
        writer.close()

    first_frame = dataset_root / "first-frames" / f"{stem}.png"
    first_frame.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes("RGB", FRAME_SIZE, frames[0]).save(first_frame)
    mask_path = (
        processed_mask_dir(dataset_root, sample.subset) / f"{stem}.png"
        if is_long else first_frame_mask_path(dataset_root, sample)
    )
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Prepared {source.name} as {sample.video} ({requested_frames} frames at 512x320)", flush=True)
    return PreparedClip(source, sample, source_size, first_frame, mask_path)


def write_dataset_index(dataset_root: Path, clips: list[PreparedClip], start_frame: int) -> Path:
    metadata = dataset_root / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(("video", "point_track", "prompt", "fps", "frames"))
        for clip in clips:
            sample = clip.sample
            writer.writerow((sample.video, sample.point_track, sample.prompt, sample.fps, sample.frames))
    atomic_json_dump(
        [
            {
                "source": str(clip.source),
                "video": clip.sample.video,
                "source_size": clip.source_size,
                "start_frame": start_frame,
                "frames": clip.sample.frames,
                "fps": clip.sample.fps,
            }
            for clip in clips
        ],
        dataset_root / "inputs.json",
    )
    return metadata


def save_provided_mask(source, destination, source_size):
    with Image.open(source) as image:
        mask = image.convert("L")
    if mask.size not in (FRAME_SIZE, source_size):
        raise ValueError(f"Tool mask must match the GT size {source_size} or {FRAME_SIZE}, got {mask.size}")
    if mask.size != FRAME_SIZE:
        mask = mask.resize(FRAME_SIZE, Image.Resampling.NEAREST)
    Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255).save(destination)


def check_tool_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    if not np.any(mask > 0) or not np.any(mask == 0):
        raise ValueError(
            f"{path} must contain both instrument and tissue pixels. "
            "Select another --start-frame or pass --tool-mask for a single video."
        )


def install_reference_tracks(tracks, dataset_root, sample, is_long):
    ground_truth_stem = historical_gt_track_stem if is_long else gt_track_stem
    for region in ("tool", "tissue"):
        source = pred_track_stem(tracks, sample, region)
        target = ground_truth_stem(dataset_root, sample, region)
        target.parent.mkdir(parents=True, exist_ok=True)
        for field in ("tracks", "visibility"):
            Path(f"{source}_{field}.npy").replace(Path(f"{target}_{field}.npy"))
