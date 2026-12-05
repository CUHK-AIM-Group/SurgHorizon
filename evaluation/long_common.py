#!/usr/bin/env python3
"""Helpers specific to the 801-frame GraSP long-video benchmark."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from common import Sample, compact_layout_root, first_frame_mask_path, gt_track_stem


@lru_cache(maxsize=None)
def _processed_masks(mask_dir: Path) -> dict[tuple[str, str], Path]:
    mapping: dict[tuple[str, str], Path] = {}
    for path in mask_dir.glob("*.png"):
        parts = path.stem.split("_")
        if len(parts) < 3:
            continue
        key = (parts[0], parts[1])
        if key in mapping:
            raise ValueError(f"Duplicate processed mask key {key}: {path}")
        mapping[key] = path
    return mapping


def processed_first_frame_mask(dataset_root: Path, sample: Sample) -> Path:
    """Resolve a first-frame mask in either long-video layout."""
    if compact_layout_root(dataset_root, sample) is not None:
        return first_frame_mask_path(dataset_root, sample)

    parts = sample.stem_path.name.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected long-video stem: {sample.stem_path.name}")
    mask_dir = processed_mask_dir(dataset_root, sample.subset)
    path = _processed_masks(mask_dir).get((parts[0], parts[1]))
    if path is None:
        raise FileNotFoundError(
            f"No processed first-frame mask for {sample.video} in {mask_dir}"
        )
    return path


def historical_gt_track_stem(
    dataset_root: Path, sample: Sample, track_type: str
) -> Path:
    parent = Path(f"{sample.video_path.parent}_{track_type}tracks")
    return dataset_root / parent / sample.stem_path.name


def processed_mask_dir(dataset_root: Path, subset: str) -> Path:
    return (
        dataset_root
        / subset
        / "processed"
        / "processed_sampled_based_on_mask_512x320_first_frame_segmask"
    )



def long_gt_track_stem(dataset_root: Path, sample: Sample, track_type: str) -> Path:
    if compact_layout_root(dataset_root, sample) is not None:
        return gt_track_stem(dataset_root, sample, track_type)
    return historical_gt_track_stem(dataset_root, sample, track_type)
