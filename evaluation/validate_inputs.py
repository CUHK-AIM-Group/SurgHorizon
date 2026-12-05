#!/usr/bin/env python3
"""Validate metadata, videos, masks and Tool/Tissue GT arrays."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from imageio_ffmpeg import count_frames_and_secs

from common import (
    first_frame_mask_path,
    gt_track_stem,
    load_samples,
    validate_input_paths,
)
from long_common import long_gt_track_stem, processed_first_frame_mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path)
    parser.add_argument(
        "--mode", choices=("short", "long"),
        help="Override the workflow selected from the reference video length.",
    )
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    samples = load_samples(args.metadata)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    errors: list[str] = []
    for sample in samples:
        video = args.dataset_root / sample.video_path
        frames = sample.frames
        if video.is_file():
            try:
                frames, _ = count_frames_and_secs(str(video))
            except (OSError, RuntimeError) as error:
                errors.append(f"Cannot read frame count for {sample.video}: {error}")
        is_long = args.mode == "long" or (
            args.mode is None and frames is not None and frames > 81
        )
        mask_path = processed_first_frame_mask if is_long else first_frame_mask_path
        track_stem = long_gt_track_stem if is_long else gt_track_stem
        errors.extend(validate_input_paths(
            [sample], args.dataset_root, args.prediction_root,
            mask_path=mask_path, track_stem=track_stem,
        ))
        for track_type in ("tool", "tissue"):
            stem = track_stem(args.dataset_root, sample, track_type)
            track_path = Path(f"{stem}_tracks.npy")
            visibility_path = Path(f"{stem}_visibility.npy")
            if not track_path.is_file() or not visibility_path.is_file():
                continue
            tracks = np.load(track_path, mmap_mode="r", allow_pickle=False)
            visibility = np.load(
                visibility_path, mmap_mode="r", allow_pickle=False
            )
            if (
                tracks.ndim != 4
                or tracks.shape[0] != 1
                or tracks.shape[-1] != 2
                or (is_long and frames is not None and tracks.shape[1] != frames)
                or visibility.shape != tracks.shape[:-1]
            ):
                errors.append(
                    f"{sample.video} {track_type}: "
                    f"{tracks.shape} vs {visibility.shape}"
                )
    print(f"samples={len(samples)} subsets={dict(Counter(s.subset for s in samples))}")
    print(f"errors={len(errors)}")
    for error in errors[:100]:
        print(error)
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
