#!/usr/bin/env python3
"""Extract benchmark-compatible Tool/Tissue CoTracker trajectories."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from common import (
    DEFAULT_COTRACKER_OFFLINE,
    DEFAULT_COTRACKER_ROOT,
    atomic_json_dump,
    first_frame_mask_path,
    gt_track_stem,
    load_samples,
    pred_track_stem,
    read_prediction,
    shard_samples,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_COTRACKER_OFFLINE)
    parser.add_argument(
        "--cotracker-root", type=Path, default=DEFAULT_COTRACKER_ROOT,
        help="Override the bundled CoTracker source directory",
    )
    parser.add_argument("--grid-size", type=int, default=35)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--extract-reference", action="store_true",
        help="Extract reference trajectories without requiring existing ground-truth tracks",
    )
    return parser.parse_args()


def load_cotracker(checkpoint: Path, cotracker_root: Path | None):
    if cotracker_root is not None:
        cotracker_root = cotracker_root.expanduser().resolve()
        if not (cotracker_root / "cotracker" / "predictor.py").is_file():
            raise ValueError(f"Invalid CoTracker checkout: {cotracker_root}")
        sys.path.insert(0, str(cotracker_root))
    from cotracker.predictor import CoTrackerPredictor

    model = CoTrackerPredictor(
        checkpoint=str(checkpoint), offline=True, v2=False, window_len=60
    )
    return model.eval().to("cuda")


def pair_exists(stem: Path) -> bool:
    return Path(f"{stem}_tracks.npy").is_file() and Path(
        f"{stem}_visibility.npy"
    ).is_file()


def save_pair(stem: Path, tracks: np.ndarray, visibility: np.ndarray) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{stem}_tracks.npy", tracks, allow_pickle=False)
    np.save(f"{stem}_visibility.npy", visibility, allow_pickle=False)


def main() -> int:
    args = parse_args()
    args.metadata = args.metadata.expanduser().resolve()
    args.prediction_root = args.prediction_root.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if args.cotracker_root is not None:
        args.cotracker_root = args.cotracker_root.expanduser().resolve()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    samples = shard_samples(
        load_samples(args.metadata),
        args.shard_id,
        args.num_shards,
        args.max_samples,
    )
    model = load_cotracker(args.checkpoint, args.cotracker_root)
    completed = skipped = failed = 0
    started = time.time()
    records: list[dict[str, object]] = []

    for sample in tqdm(samples, desc=f"CoTracker shard {args.shard_id}"):
        tool_stem = pred_track_stem(args.output_dir, sample, "tool")
        tissue_stem = pred_track_stem(args.output_dir, sample, "tissue")
        if (
            not args.overwrite
            and pair_exists(tool_stem)
            and pair_exists(tissue_stem)
        ):
            skipped += 1
            continue
        try:
            video_np = read_prediction(args.prediction_root / sample.video_path)
            _, height, width, _ = video_np.shape
            mask_np = np.asarray(
                Image.open(first_frame_mask_path(args.dataset_root, sample))
            )
            if mask_np.ndim == 3:
                mask_np = mask_np.mean(axis=-1)
            if mask_np.shape != (height, width):
                mask_np = np.asarray(
                    Image.fromarray(mask_np.astype(np.uint8)).resize(
                        (width, height), resample=Image.Resampling.NEAREST
                    )
                )
            mask_tensor = (
                torch.from_numpy(np.array(mask_np, copy=True))
                .float()[None, None]
                .to("cuda")
            )
            video = (
                torch.from_numpy(video_np)
                .permute(0, 3, 1, 2)[None]
                .float()
                .to("cuda")
            )
            with torch.inference_mode():
                tool_tracks_t, tool_visibility_t = model(
                    video,
                    segm_mask=(mask_tensor > 0).float(),
                    grid_size=args.grid_size,
                )
                tissue_tracks_t, tissue_visibility_t = model(
                    video,
                    segm_mask=(mask_tensor == 0).float(),
                    grid_size=args.grid_size,
                )
            tool_tracks = tool_tracks_t.cpu().numpy()
            tool_visibility = tool_visibility_t.cpu().numpy()
            tissue_tracks = tissue_tracks_t.cpu().numpy()
            tissue_visibility = tissue_visibility_t.cpu().numpy()

            if not args.extract_reference:
                expected_tool = np.load(
                    f"{gt_track_stem(args.dataset_root, sample, 'tool')}_tracks.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                ).shape[2]
                expected_tissue = np.load(
                    f"{gt_track_stem(args.dataset_root, sample, 'tissue')}_tracks.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                ).shape[2]
                if tool_tracks.shape[2] != expected_tool:
                    raise ValueError(
                        f"Tool query count mismatch: {tool_tracks.shape[2]} vs "
                        f"GT {expected_tool}"
                    )
                if tissue_tracks.shape[2] != expected_tissue:
                    raise ValueError(
                        f"Tissue query count mismatch: {tissue_tracks.shape[2]} vs "
                        f"GT {expected_tissue}"
                    )
            save_pair(tool_stem, tool_tracks, tool_visibility)
            save_pair(tissue_stem, tissue_tracks, tissue_visibility)
            completed += 1
            records.append(
                {
                    "video": sample.video,
                    "ok": True,
                    "frames": int(tool_tracks.shape[1]),
                    "tool_points": int(tool_tracks.shape[2]),
                    "tissue_points": int(tissue_tracks.shape[2]),
                }
            )
            del (
                video,
                tool_tracks_t,
                tool_visibility_t,
                tissue_tracks_t,
                tissue_visibility_t,
            )
        except Exception as exc:
            failed += 1
            records.append(
                {"video": sample.video, "ok": False, "error": repr(exc)}
            )
            print(f"FAIL {sample.video}: {exc!r}", flush=True)

    report = {
        "metadata": str(args.metadata),
        "prediction_root": str(args.prediction_root),
        "dataset_root": str(args.dataset_root),
        "output_dir": str(args.output_dir),
        "cotracker_repo": str(args.cotracker_root) if args.cotracker_root else None,
        "checkpoint": str(args.checkpoint),
        "grid_size": args.grid_size,
        "compatibility": (
            "independent Tool/Tissue forwards; all-track pass omitted"
        ),
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "elapsed_seconds": time.time() - started,
        "records": records,
    }
    report_path = (
        args.output_dir
        / "_logs"
        / f"track_extraction_shard_{args.shard_id:02d}.json"
    )
    atomic_json_dump(report, report_path)
    print(
        f"TRACKS_DONE completed={completed} skipped={skipped} failed={failed} "
        f"report={report_path}"
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
