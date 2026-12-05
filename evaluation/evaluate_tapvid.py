#!/usr/bin/env python3
"""Evaluate Tool/Tissue AJ and average points-within-threshold."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (
    atomic_json_dump,
    gt_track_stem,
    load_samples,
    pred_track_stem,
)
from tapvid import compute_tapvid_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--allow-missing", action="store_true")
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
) -> dict[str, float]:
    frames = min(gt_tracks.shape[1], pred_tracks.shape[1])
    gt_tracks = gt_tracks[:, :frames]
    gt_visibility = gt_visibility[:, :frames]
    pred_tracks = pred_tracks[:, :frames]
    pred_visibility = pred_visibility[:, :frames]
    if gt_tracks.shape[2] != pred_tracks.shape[2]:
        raise ValueError(
            f"Point count mismatch: GT {gt_tracks.shape}, pred {pred_tracks.shape}"
        )

    gt_tracks_tv = np.transpose(gt_tracks, (0, 2, 1, 3)).copy()
    pred_tracks_tv = np.transpose(pred_tracks, (0, 2, 1, 3)).copy()
    gt_occluded = ~np.transpose(gt_visibility, (0, 2, 1)).astype(bool)
    pred_occluded = ~np.transpose(pred_visibility, (0, 2, 1)).astype(bool)

    initial_error = float(np.max(np.linalg.norm(
        gt_tracks_tv[:, :, 0] - pred_tracks_tv[:, :, 0], axis=-1
    )))
    if initial_error > 0.05:
        raise ValueError(
            f"Initial CoTracker queries are not aligned; max error={initial_error}"
        )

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
    keys = ["average_jaccard", "average_pts_within_thresh"]
    return {key: float(np.asarray(raw[key]).mean()) for key in keys}


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for track_type in ("tool", "tissue"):
        selected = [
            row[track_type]
            for row in rows
            if track_type in row and isinstance(row[track_type], dict)
        ]
        summary[track_type] = {
            key: float(np.mean([item[key] for item in selected]))
            for key in ("average_jaccard", "average_pts_within_thresh")
        }
    summary["n_samples"] = len(rows)
    return summary


def main() -> int:
    args = parse_args()
    args.metadata = args.metadata.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.track_dir = args.track_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    started = time.time()

    detailed: list[dict[str, object]] = []
    missing: list[str] = []
    by_subset_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    samples = load_samples(args.metadata)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    for sample in samples:
        row: dict[str, object] = {"video": sample.video, "subset": sample.subset}
        try:
            for track_type in ("tool", "tissue"):
                gt = load_pair(gt_track_stem(args.dataset_root, sample, track_type))
                pred = load_pair(pred_track_stem(args.track_dir, sample, track_type))
                row[track_type] = compute_one(*gt, *pred)
            detailed.append(row)
            by_subset_rows[sample.subset].append(row)
        except FileNotFoundError as exc:
            missing.append(f"{sample.video}: {exc.filename}")
            if not args.allow_missing:
                raise

    if not detailed:
        raise RuntimeError("No samples were evaluated")
    summary = summarize(detailed)
    summary["by_subset"] = {
        subset: summarize(rows) for subset, rows in sorted(by_subset_rows.items())
    }
    summary["missing"] = missing
    summary["elapsed_seconds"] = time.time() - started
    summary["aggregation"] = "macro average: frames/points -> video -> dataset"
    summary["query_mode"] = "first"

    atomic_json_dump(detailed, args.output_dir / "tapvid_detailed.json")
    atomic_json_dump(summary, args.output_dir / "tapvid_summary.json")
    print(f"TAPVID_DONE output={args.output_dir / 'tapvid_summary.json'}")
    for track_type in ("tool", "tissue"):
        values = summary[track_type]
        print(
            f"{track_type}: AJ={values['average_jaccard']:.6f} "
            f"APWT={values['average_pts_within_thresh']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
