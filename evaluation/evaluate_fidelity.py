#!/usr/bin/env python3
"""Batched PSNR/SSIM/LPIPS evaluation with one decode pass per video."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from common import atomic_json_dump, load_samples, prediction_frames, shard_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def to_tensor(frames: list[np.ndarray], device: torch.device) -> torch.Tensor:
    array = np.stack(frames)
    return (
        torch.from_numpy(array)
        .permute(0, 3, 1, 2)
        .float()
        .div_(255.0)
        .to(device, non_blocking=True)
    )


def evaluate_video(
    gt_path: Path,
    pred_path: Path,
    metric_functions: dict[str, torch.nn.Module],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, float], int]:
    scores: dict[str, list[float]] = {key: [] for key in metric_functions}
    gt_iterator = iio.imiter(gt_path, plugin="FFMPEG")
    pred_iterator = prediction_frames(pred_path)
    gt_batch: list[np.ndarray] = []
    pred_batch: list[np.ndarray] = []
    frame_count = 0

    def flush() -> None:
        nonlocal frame_count
        if not gt_batch:
            return
        gt_tensor = to_tensor(gt_batch, device)
        pred_tensor = to_tensor(pred_batch, device)
        if gt_tensor.shape != pred_tensor.shape:
            raise ValueError(
                f"Aligned frame tensor mismatch: {gt_tensor.shape} vs "
                f"{pred_tensor.shape}"
            )
        with torch.inference_mode():
            for name, metric in metric_functions.items():
                values = metric(pred_tensor, gt_tensor).reshape(-1)
                scores[name].extend(float(value) for value in values.cpu())
        frame_count += len(gt_batch)
        gt_batch.clear()
        pred_batch.clear()
        del gt_tensor, pred_tensor

    sentinel = object()
    for gt_frame, pred_frame in zip_longest(
        gt_iterator, pred_iterator, fillvalue=sentinel
    ):
        if gt_frame is sentinel or pred_frame is sentinel:
            raise ValueError(
                f"Frame count mismatch for {gt_path} and {pred_path}"
            )
        gt_frame = np.asarray(gt_frame)
        pred_frame = np.asarray(pred_frame)
        if gt_frame.shape != pred_frame.shape:
            raise ValueError(
                f"Frame shape mismatch for {gt_path} and {pred_path}: "
                f"{gt_frame.shape} vs {pred_frame.shape}"
            )
        gt_batch.append(np.ascontiguousarray(gt_frame))
        pred_batch.append(np.ascontiguousarray(pred_frame))
        if len(gt_batch) >= batch_size:
            flush()
    flush()
    if frame_count == 0:
        raise ValueError(f"No aligned frames: {gt_path} vs {pred_path}")
    return (
        {name: float(np.mean(values)) for name, values in scores.items()},
        frame_count,
    )


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in ("psnr", "ssim", "lpips")
    } | {"n_samples": len(rows)}


def main() -> int:
    args = parse_args()
    import pyiqa
    args.metadata = args.metadata.expanduser().resolve()
    args.prediction_root = args.prediction_root.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric_functions = {
        name: pyiqa.create_metric(name, device=device).eval()
        for name in ("psnr", "ssim", "lpips")
    }

    started = time.time()
    detailed: list[dict[str, object]] = []
    by_subset_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    missing: list[str] = []
    samples = shard_samples(
        load_samples(args.metadata),
        args.shard_id,
        args.num_shards,
        args.max_samples,
    )
    for index, sample in enumerate(samples, 1):
        gt_path = args.dataset_root / sample.video_path
        pred_path = args.prediction_root / sample.video_path
        if not pred_path.is_file():
            message = f"{sample.video}: missing prediction {pred_path}"
            missing.append(message)
            if args.allow_missing:
                continue
            raise FileNotFoundError(message)
        values, frames = evaluate_video(
            gt_path,
            pred_path,
            metric_functions,
            device,
            args.batch_size,
        )
        row: dict[str, object] = {
            "video": sample.video,
            "subset": sample.subset,
            "frames": frames,
            **values,
        }
        detailed.append(row)
        by_subset_rows[sample.subset].append(row)
        print(
            f"[{index}/{len(samples)}] {sample.video} "
            f"PSNR={values['psnr']:.4f} SSIM={values['ssim']:.4f} "
            f"LPIPS={values['lpips']:.4f}",
            flush=True,
        )

    if not detailed:
        raise RuntimeError("No samples were evaluated")
    summary = summarize(detailed)
    summary["by_subset"] = {
        subset: summarize(rows) for subset, rows in sorted(by_subset_rows.items())
    }
    summary["missing"] = missing
    summary["elapsed_seconds"] = time.time() - started
    summary["aggregation"] = "macro average: frames -> video -> dataset"
    summary["device"] = str(device)
    summary["batch_size"] = args.batch_size

    atomic_json_dump(detailed, args.output_dir / "fidelity_detailed.json")
    atomic_json_dump(summary, args.output_dir / "fidelity_summary.json")
    print(
        f"FIDELITY_DONE PSNR={summary['psnr']:.6f} "
        f"SSIM={summary['ssim']:.6f} LPIPS={summary['lpips']:.6f} "
        f"output={args.output_dir / 'fidelity_summary.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
