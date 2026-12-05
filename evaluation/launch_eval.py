#!/usr/bin/env python3
"""Evaluate short or long videos with TAP-Vid, fidelity and Motion Smoothness."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from imageio_ffmpeg import count_frames_and_secs

from common import (
    DEFAULT_COTRACKER_OFFLINE,
    DEFAULT_COTRACKER_ONLINE,
    atomic_json_dump,
    default_gpu,
    load_samples,
    shard_samples,
    run_script,
)
from evaluate_motion_smoothness import DEFAULT_AMT_CHECKPOINT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path,
        help="Override CoTracker weights for an evaluation with a single clip-length group",
    )
    parser.add_argument("--cotracker-root", type=Path)
    parser.add_argument("--amt-checkpoint", type=Path, default=DEFAULT_AMT_CHECKPOINT)
    parser.add_argument("--vbench-root", type=Path, help="Directory containing the vbench package")
    parser.add_argument("--gpu", default=default_gpu(), help="Default GPU for tracking, fidelity and smoothness")
    parser.add_argument("--track-gpus", help="Comma-separated CoTracker GPUs; defaults to --gpu")
    parser.add_argument("--fidelity-gpu", help="Override the GPU used for fidelity")
    parser.add_argument("--expected-frames", type=int, help="Override the expected track length for long videos without a frames field")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--overwrite-tracks", action="store_true")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    return args


def evaluate_tracks(samples, is_long, args, metadata, dataset_root, prediction_root, output_dir, track_gpus):
    track_dir = output_dir / "tracks"
    result_dir = output_dir / "results"
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    if metadata is None:
        metadata = log_dir / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            rows = [asdict(sample) for sample in samples]
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    default_checkpoint = DEFAULT_COTRACKER_ONLINE if is_long else DEFAULT_COTRACKER_OFFLINE
    checkpoint = (args.checkpoint or default_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    track_script = "extract_long_tracks.py" if is_long else "extract_tool_tissue_tracks.py"
    track_input = "--video-root" if is_long else "--prediction-root"
    track_gpus = track_gpus[:len(samples)]
    selected = ["--metadata", metadata, "--max-samples", len(samples)]
    track_args = [
        *selected, "--dataset-root", dataset_root, track_input, prediction_root,
        "--output-dir", track_dir, "--checkpoint", checkpoint, "--num-shards", len(track_gpus),
    ]
    if args.cotracker_root is not None:
        track_args += ["--cotracker-root", args.cotracker_root]
    if args.overwrite_tracks:
        track_args.append("--overwrite")

    with ThreadPoolExecutor(max_workers=len(track_gpus)) as pool:
        jobs = [
            pool.submit(
                run_script, track_script, [*track_args, "--shard-id", index],
                log_dir / f"tracks_shard_{index:02d}.log", gpu=gpu,
            )
            for index, gpu in enumerate(track_gpus)
        ]
        for job in jobs:
            job.result()

    results = [*selected, "--output-dir", result_dir]
    if is_long:
        expected = ["--expected-frames", args.expected_frames] if args.expected_frames is not None else []
        run_script(
            "evaluate_long_tapvid.py",
            [*results, "--gt-track-dir", dataset_root, "--pred-track-dir", track_dir, *expected],
            log_dir / "tapvid.log",
        )
    else:
        run_script(
            "evaluate_tapvid.py",
            [*results, "--dataset-root", dataset_root, "--track-dir", track_dir],
            log_dir / "tapvid.log",
        )
    score = json.loads((result_dir / "tapvid_summary.json").read_text(encoding="utf-8"))
    if score["n_samples"] != len(samples):
        raise RuntimeError("TAP-Vid summary has an unexpected number of videos")
    return score


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    metadata = args.metadata.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    prediction_root = args.prediction_root.expanduser().resolve()
    amt_checkpoint = args.amt_checkpoint.expanduser().resolve()
    if not amt_checkpoint.is_file():
        raise FileNotFoundError(amt_checkpoint)
    samples = shard_samples(load_samples(metadata), 0, 1, args.max_samples)
    groups = {"short": [], "long": []}
    for sample in samples:
        for root in (dataset_root, prediction_root):
            video = root / sample.video_path
            if not video.is_file():
                raise FileNotFoundError(video)
        frames, _ = count_frames_and_secs(str(dataset_root / sample.video_path))
        if frames < 1:
            raise ValueError(f"No frames decoded from {sample.video}")
        groups["short" if frames <= 81 else "long"].append(sample)
    groups = {name: group for name, group in groups.items() if group}
    mixed = len(groups) > 1
    if mixed and args.checkpoint is not None:
        raise ValueError("--checkpoint requires a dataset with a single clip-length group")
    print("Detected evaluation groups: " + ", ".join(f"{name}={len(group)}" for name, group in groups.items()))

    track_gpus = [gpu.strip() for gpu in (args.track_gpus or args.gpu).split(",")]
    if "" in track_gpus or len(set(track_gpus)) != len(track_gpus):
        raise ValueError("Specify one or more distinct CoTracker GPUs")
    track_gpus = track_gpus[:max(map(len, groups.values()))]
    result_dir = output_dir / "results"
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    predicted = ["--metadata", metadata, "--max-samples", len(samples),
                 "--output-dir", result_dir, "--prediction-root", prediction_root]
    fidelity_gpu = args.fidelity_gpu or args.gpu

    def evaluate_fidelity():
        run_script(
            "evaluate_fidelity.py",
            [*predicted, "--dataset-root", dataset_root, "--batch-size", args.batch_size],
            log_dir / "fidelity.log",
            gpu=fidelity_gpu,
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fidelity_job = pool.submit(evaluate_fidelity) if fidelity_gpu not in track_gpus else None
        tapvid_scores = [
            evaluate_tracks(
                group, name == "long", args, None if mixed else metadata, dataset_root,
                prediction_root, output_dir / name if mixed else output_dir, track_gpus,
            )
            for name, group in groups.items()
        ]
        if fidelity_job is None:
            evaluate_fidelity()
        else:
            fidelity_job.result()

    smoothness_args = [*predicted, "--amt-checkpoint", amt_checkpoint]
    if args.vbench_root is not None:
        smoothness_args += ["--vbench-root", args.vbench_root]
    run_script(
        "evaluate_motion_smoothness.py",
        smoothness_args,
        log_dir / "motion_smoothness.log",
        gpu=args.gpu,
    )
    scores = {
        name: json.loads((result_dir / f"{name}_summary.json").read_text(encoding="utf-8"))
        for name in ("fidelity", "motion_smoothness")
    }
    if any(metric["n_samples"] != len(samples) for metric in scores.values()):
        raise RuntimeError("Metric summaries disagree on the number of evaluated videos")
    summary = {
        "n_samples": len(samples),
        **{
            kind: {
                metric: sum(score[kind][metric] * score["n_samples"] for score in tapvid_scores) / len(samples)
                for metric in tapvid_scores[0][kind]
            }
            for kind in ("tool", "tissue")
        },
        **{name: scores["fidelity"][name] for name in ("psnr", "ssim", "lpips")},
        "motion_smoothness": scores["motion_smoothness"]["motion_smoothness"],
    }
    summary_path = result_dir / "all_metrics.json"
    atomic_json_dump(summary, summary_path)
    print(json.dumps(summary, indent=2))
    print(f"EVAL_DONE results={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
