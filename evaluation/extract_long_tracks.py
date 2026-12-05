#!/usr/bin/env python3
"""Extract long Tool/Tissue trajectories using processed PNG masks."""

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
    DEFAULT_COTRACKER_ONLINE,
    DEFAULT_COTRACKER_ROOT,
    atomic_json_dump,
    load_samples,
    pred_track_stem,
    read_prediction,
    shard_samples,
)
from long_common import processed_first_frame_mask



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_COTRACKER_ONLINE)
    parser.add_argument(
        "--cotracker-root", type=Path, default=DEFAULT_COTRACKER_ROOT,
        help="Override the bundled CoTracker source directory",
    )
    parser.add_argument("--grid-size", type=int, default=35)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_cotracker(checkpoint: Path, cotracker_root: Path | None):
    if cotracker_root is not None:
        cotracker_root = cotracker_root.expanduser().resolve()
        if not (cotracker_root / "cotracker" / "predictor.py").is_file():
            raise ValueError(f"Invalid CoTracker checkout: {cotracker_root}")
        sys.path.insert(0, str(cotracker_root))
    from cotracker.predictor import CoTrackerOnlinePredictor

    return CoTrackerOnlinePredictor(
        checkpoint=str(checkpoint), offline=False, v2=False, window_len=16
    ).eval().to("cuda")



def get_queries_from_mask(
    segm_mask: torch.Tensor,
    grid_size: int,
    video_hw: tuple[int, int],
) -> torch.Tensor:
    """Match the historical long benchmark's original-resolution sampling."""
    from cotracker.models.core.model_utils import get_points_on_a_grid

    height, width = video_hw
    grid_pts = get_points_on_a_grid(
        grid_size, (height, width), device=segm_mask.device
    )
    point_mask = segm_mask[0, 0][
        grid_pts[0, :, 1].round().long().clamp(0, height - 1),
        grid_pts[0, :, 0].round().long().clamp(0, width - 1),
    ].bool()
    grid_pts = grid_pts[:, point_mask]
    if grid_pts.shape[1] == 0:
        raise ValueError("segmentation mask selected zero CoTracker query points")
    return torch.cat(
        [torch.zeros_like(grid_pts[:, :, :1]), grid_pts], dim=2
    )


def run_online_cotracker(
    model,
    video_np: np.ndarray,
    queries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream a long CPU-resident video through CoTracker's online model."""
    total_frames = video_np.shape[0]
    first_frame = (
        torch.from_numpy(video_np[:1])
        .permute(0, 3, 1, 2)[None]
        .float()
        .to("cuda")
    )
    model(
        video_chunk=first_frame,
        is_first_step=True,
        queries=queries,
        add_support_grid=True,
    )
    del first_frame

    pred_tracks = pred_visibility = None
    for start in range(0, total_frames - model.step, model.step):
        chunk = (
            torch.from_numpy(video_np[start : start + model.step * 2])
            .permute(0, 3, 1, 2)[None]
            .float()
            .to("cuda")
        )
        pred_tracks, pred_visibility = model(
            video_chunk=chunk,
            add_support_grid=True,
        )
        del chunk
    if pred_tracks is None or pred_visibility is None:
        raise RuntimeError(f"video has too few frames for online CoTracker: {total_frames}")
    if pred_tracks.shape[1] != total_frames:
        raise RuntimeError(
            f"CoTracker returned {pred_tracks.shape[1]} frames, expected {total_frames}"
        )
    return pred_tracks, pred_visibility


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
    samples = shard_samples(
        load_samples(args.metadata),
        args.shard_id,
        args.num_shards,
        args.max_samples,
    )
    model = load_cotracker(args.checkpoint, args.cotracker_root)
    completed = skipped = failed = 0
    records: list[dict[str, object]] = []
    started = time.time()
    for sample in tqdm(samples, desc=f"Long CoTracker shard {args.shard_id}"):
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
            video_np = read_prediction(args.video_root / sample.video_path)
            _, height, width, _ = video_np.shape
            mask_np = np.asarray(
                Image.open(processed_first_frame_mask(args.dataset_root, sample))
            )
            if mask_np.ndim == 3:
                mask_np = mask_np.mean(axis=-1)
            if mask_np.shape != (height, width):
                mask_np = np.asarray(
                    Image.fromarray(mask_np.astype(np.uint8)).resize(
                        (width, height), resample=Image.Resampling.NEAREST
                    )
                )
            mask = (
                torch.from_numpy(np.array(mask_np, copy=True))
                .float()[None, None]
                .to("cuda")
            )
            with torch.inference_mode():
                tool_queries = get_queries_from_mask(
                    (mask > 0).float(), args.grid_size, (height, width)
                )
                tool_tracks_t, tool_visibility_t = run_online_cotracker(
                    model, video_np, tool_queries
                )
                tissue_queries = get_queries_from_mask(
                    (mask == 0).float(), args.grid_size, (height, width)
                )
                tissue_tracks_t, tissue_visibility_t = run_online_cotracker(
                    model, video_np, tissue_queries
                )
            save_pair(
                tool_stem,
                tool_tracks_t.cpu().numpy(),
                tool_visibility_t.cpu().numpy(),
            )
            save_pair(
                tissue_stem,
                tissue_tracks_t.cpu().numpy(),
                tissue_visibility_t.cpu().numpy(),
            )
            completed += 1
            records.append(
                {
                    "video": sample.video,
                    "frames": int(tool_tracks_t.shape[1]),
                    "tool_points": int(tool_tracks_t.shape[2]),
                    "tissue_points": int(tissue_tracks_t.shape[2]),
                    "ok": True,
                }
            )
            del mask, tool_queries, tissue_queries
            del tool_tracks_t, tool_visibility_t
            del tissue_tracks_t, tissue_visibility_t
            torch.cuda.empty_cache()
        except Exception as exc:
            failed += 1
            records.append({"video": sample.video, "ok": False, "error": repr(exc)})
            print(f"FAIL {sample.video}: {exc!r}", flush=True)
    report = {
        "video_root": str(args.video_root),
        "dataset_root": str(args.dataset_root),
        "checkpoint": str(args.checkpoint),
        "query_protocol": "historical_long_original_resolution",
        "output_dir": str(args.output_dir),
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
        f"LONG_TRACKS_DONE completed={completed} skipped={skipped} failed={failed} "
        f"report={report_path}"
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
