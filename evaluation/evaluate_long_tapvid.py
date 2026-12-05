#!/usr/bin/env python3
"""Evaluate long Tool/Tissue trajectories from generic GT/pred track roots."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import atomic_json_dump, load_samples, pred_track_stem
from long_common import long_gt_track_stem
from tapvid import compute_tapvid_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gt-track-dir", type=Path, required=True)
    parser.add_argument("--pred-track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--max-samples", type=int)
    return parser.parse_args()


def load_pair(stem: Path) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.load(f"{stem}_tracks.npy", allow_pickle=False),
        np.load(f"{stem}_visibility.npy", allow_pickle=False),
    )


def compute_one(
    gt_tracks: np.ndarray,
    gt_visibility: np.ndarray,
    pred_tracks: np.ndarray,
    pred_visibility: np.ndarray,
    expected_frames: int,
) -> dict[str, float]:
    if gt_tracks.shape != pred_tracks.shape:
        raise ValueError(f"Track shape mismatch: {gt_tracks.shape} vs {pred_tracks.shape}")
    if gt_visibility.shape != pred_visibility.shape:
        raise ValueError(
            f"Visibility shape mismatch: {gt_visibility.shape} vs "
            f"{pred_visibility.shape}"
        )
    if gt_tracks.shape[1] != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} frames, found {gt_tracks.shape[1]}"
        )
    gt_tracks_tv = np.transpose(gt_tracks, (0, 2, 1, 3)).copy()
    pred_tracks_tv = np.transpose(pred_tracks, (0, 2, 1, 3)).copy()
    gt_occluded = ~np.transpose(gt_visibility, (0, 2, 1)).astype(bool)
    pred_occluded = ~np.transpose(pred_visibility, (0, 2, 1)).astype(bool)
    batch, points, _, _ = gt_tracks_tv.shape
    query_points = np.zeros((batch, points, 3), dtype=np.float64)
    query_points[..., 1] = gt_tracks_tv[:, :, 0, 1]
    query_points[..., 2] = gt_tracks_tv[:, :, 0, 0]
    raw = compute_tapvid_metrics(
        query_points=query_points,
        gt_occluded=gt_occluded,
        gt_tracks=gt_tracks_tv,
        pred_occluded=pred_occluded,
        pred_tracks=pred_tracks_tv,
        query_mode="first",
    )
    return {
        key: float(np.asarray(raw[key]).mean())
        for key in ("average_jaccard", "average_pts_within_thresh")
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {"n_samples": len(rows)}
    for track_type in ("tool", "tissue"):
        result[track_type] = {
            key: float(np.mean([row[track_type][key] for row in rows]))
            for key in ("average_jaccard", "average_pts_within_thresh")
        }
    return result


def main() -> int:
    args = parse_args()
    started = time.time()
    detailed: list[dict[str, object]] = []
    by_subset: dict[str, list[dict[str, object]]] = defaultdict(list)
    samples = load_samples(args.metadata)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    for sample in samples:
        expected_frames = sample.frames or args.expected_frames
        row: dict[str, object] = {"video": sample.video, "subset": sample.subset}
        for track_type in ("tool", "tissue"):
            gt = load_pair(
                long_gt_track_stem(args.gt_track_dir, sample, track_type)
            )
            expected_frames = expected_frames or gt[0].shape[1]
            pred = load_pair(pred_track_stem(args.pred_track_dir, sample, track_type))
            row[track_type] = compute_one(*gt, *pred, expected_frames)
        row["frames"] = expected_frames
        detailed.append(row)
        by_subset[sample.subset].append(row)
    summary = summarize(detailed)
    summary["by_subset"] = {
        key: summarize(value) for key, value in sorted(by_subset.items())
    }
    summary["elapsed_seconds"] = time.time() - started
    frame_counts = sorted({row["frames"] for row in detailed})
    summary["expected_frames"] = frame_counts[0] if len(frame_counts) == 1 else None
    summary["frame_counts"] = frame_counts
    summary["aggregation"] = "macro average: frames/points -> video -> dataset"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(detailed, args.output_dir / "tapvid_detailed.json")
    atomic_json_dump(summary, args.output_dir / "tapvid_summary.json")
    print(f"LONG_TAPVID_DONE output={args.output_dir / 'tapvid_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
