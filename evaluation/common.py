#!/usr/bin/env python3
"""Shared helpers for the standalone evaluation toolkit."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import imageio.v3 as iio
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COTRACKER_ROOT = REPO_ROOT / "third_party/cotracker"
DEFAULT_COTRACKER_ONLINE = REPO_ROOT / "weights/cotracker/scaled_online.pth"
DEFAULT_COTRACKER_OFFLINE = REPO_ROOT / "weights/cotracker/scaled_offline.pth"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass(frozen=True)
class Sample:
    video: str
    point_track: str
    prompt: str = ""
    fps: float | None = None
    frames: int | None = None
    dataset: str = ""

    @property
    def subset(self) -> str:
        if self.dataset:
            return self.dataset
        return self.video.replace("\\", "/").strip("/").split("/", 1)[0]

    @property
    def video_path(self) -> Path:
        return Path(self.video)

    @property
    def stem_path(self) -> Path:
        return self.video_path.with_suffix("")


def load_samples(metadata: Path) -> list[Sample]:
    metadata = metadata.expanduser().resolve()
    with metadata.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"video", "point_track"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{metadata} must contain columns {sorted(required)}; "
                f"found {reader.fieldnames}"
            )
        samples = []
        for row in reader:
            video = (row.get("video") or "").strip()
            if not video:
                continue
            fps = (row.get("fps") or "").strip()
            frames = (row.get("frames") or "").strip()
            samples.append(Sample(
                video=video,
                point_track=(row.get("point_track") or "").strip(),
                prompt=(row.get("prompt") or "").strip(),
                fps=float(fps) if fps else None,
                frames=int(frames) if frames else None,
                dataset=(row.get("dataset") or "").strip(),
            ))
    if not samples:
        raise ValueError(f"No samples found in {metadata}")
    for sample in samples:
        if sample.fps is not None and (not math.isfinite(sample.fps) or sample.fps <= 0):
            raise ValueError(f"Expected a positive frame rate for {sample.video}")
        if sample.frames is not None and sample.frames < 1:
            raise ValueError(f"Expected a positive frame count for {sample.video}")
        for field, value in (("video", sample.video), ("point_track", sample.point_track)):
            path = Path(value)
            if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value:
                raise ValueError(f"Expected a dataset-relative {field} path, got {value!r}")
    duplicates = len(samples) - len({sample.video for sample in samples})
    if duplicates:
        raise ValueError(f"Metadata contains {duplicates} duplicate video paths")
    return samples


def shard_samples(
    samples: list[Sample],
    shard_id: int,
    num_shards: int,
    max_samples: int | None = None,
) -> list[Sample]:
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not 0 <= shard_id < num_shards:
        raise ValueError("shard_id must satisfy 0 <= shard_id < num_shards")
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        samples = samples[:max_samples]
    return samples[shard_id::num_shards]


def prediction_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield generated HWC uint8 frames."""

    for frame in iio.imiter(path, plugin="FFMPEG"):
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Unexpected frame shape {frame.shape} in {path}")
        yield np.ascontiguousarray(frame)


def read_prediction(path: Path) -> np.ndarray:
    frames = list(prediction_frames(path))
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    return np.stack(frames)


def compact_layout_root(dataset_root: Path, sample: Sample) -> Path | None:
    videos = sample.video_path.parent
    if videos.name != "videos":
        return None
    root = dataset_root / videos.parent
    if (root / "masks").is_dir() or (root / "tracks").is_dir():
        return root
    return None


def first_frame_mask_path(dataset_root: Path, sample: Sample) -> Path:
    root = compact_layout_root(dataset_root, sample)
    if root is not None:
        return root / "masks" / sample.video_path.with_suffix(".png").name
    parent = sample.video_path.parent
    mask_parent = Path(f"{parent}_first_frame_segmask")
    return dataset_root / mask_parent / sample.video_path.with_suffix(".png").name


def gt_track_stem(dataset_root: Path, sample: Sample, track_type: str) -> Path:
    root = compact_layout_root(dataset_root, sample)
    if root is not None:
        return root / "tracks" / track_type / sample.stem_path.name
    suffix = {"tool": "_masktrack", "tissue": "_inversemasktrack"}[track_type]
    parent = Path(f"{sample.video_path.parent}{suffix}")
    return dataset_root / parent / sample.stem_path.name


def pred_track_stem(track_root: Path, sample: Sample, track_type: str) -> Path:
    return track_root / track_type / sample.stem_path


def validate_input_paths(
    samples: Iterable[Sample],
    dataset_root: Path,
    prediction_root: Path | None = None,
    *,
    mask_path: Callable[[Path, Sample], Path] = first_frame_mask_path,
    track_stem: Callable[[Path, Sample, str], Path] = gt_track_stem,
) -> list[str]:
    errors: list[str] = []
    for sample in samples:
        video = dataset_root / sample.video_path
        if not video.is_file():
            errors.append(f"missing GT video: {video}")
        track = dataset_root / sample.point_track
        for suffix in ("_tracks.npy", "_visibility.npy"):
            path = Path(f"{track}{suffix}")
            if not path.is_file():
                errors.append(f"missing conditioning track: {path}")
        try:
            mask = mask_path(dataset_root, sample)
        except (FileNotFoundError, ValueError) as error:
            errors.append(str(error))
        else:
            if not mask.is_file():
                errors.append(f"missing first-frame mask: {mask}")
        for track_type in ("tool", "tissue"):
            stem = track_stem(dataset_root, sample, track_type)
            for suffix in ("_tracks.npy", "_visibility.npy"):
                path = Path(f"{stem}{suffix}")
                if not path.is_file():
                    errors.append(f"missing GT {track_type}: {path}")
        if prediction_root is not None:
            pred = prediction_root / sample.video_path
            if not pred.is_file():
                errors.append(f"missing prediction: {pred}")
    return errors


def atomic_json_dump(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    os.replace(temp, path)


def default_gpu() -> str:
    visible = [
        gpu.strip()
        for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if gpu.strip()
    ]
    return visible[0] if visible else "0"


def run_script(script, arguments, log_path, *, gpu=None):
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    print(f"Running {script}. Log at {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "evaluation" / script), *map(str, arguments)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if completed.returncode:
        raise RuntimeError(f"{script} exited with code {completed.returncode}. See {log_path}")
