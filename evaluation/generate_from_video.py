#!/usr/bin/env python3
"""Prepare reference videos for evaluation or generate SurgHorizon predictions."""

import argparse
from pathlib import Path

from common import (
    DEFAULT_COTRACKER_OFFLINE,
    DEFAULT_COTRACKER_ONLINE,
    atomic_json_dump,
    default_gpu,
    run_script,
)
from inference import DEFAULT_LORA, DEFAULT_MODEL_ROOT, validate_inference_assets
from segment_tool import DEFAULT_SEGMENTATION_CHECKPOINT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("short", "long"), default="long",
        help="Clip length preset: long (801 frames) or short (81 frames)",
    )
    parser.add_argument("--gt-video", type=Path, required=True, help="Input video or directory of videos")
    parser.add_argument("--tool-mask", type=Path, help="Optional binary mask for the selected first frame")
    parser.add_argument("--segmentation-checkpoint", type=Path, default=DEFAULT_SEGMENTATION_CHECKPOINT)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="Write the reference clips, masks, tracks, and manifest without generating predictions",
    )
    parser.add_argument("--checkpoint", type=Path, help="Override the CoTracker weights")
    parser.add_argument("--cotracker-root", type=Path)
    parser.add_argument("--gpu", default=default_gpu())
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    return args


def main() -> int:
    from raw_video import (
        check_tool_mask,
        discover_videos,
        install_reference_tracks,
        prepare_video,
        save_provided_mask,
        write_dataset_index,
    )

    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    is_long = args.mode == "long"
    default_checkpoint = DEFAULT_COTRACKER_ONLINE if is_long else DEFAULT_COTRACKER_OFFLINE
    checkpoint = (args.checkpoint or default_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    track_script = "extract_long_tracks.py" if is_long else "extract_tool_tissue_tracks.py"
    track_input = "--video-root" if is_long else "--prediction-root"
    source = args.gt_video.expanduser().resolve()
    videos = discover_videos(source)[:args.max_samples]
    if args.tool_mask is not None and source.is_dir():
        raise ValueError("--tool-mask is only supported with a single GT video file")
    mask_source = (args.tool_mask or args.segmentation_checkpoint).expanduser().resolve()
    if not mask_source.is_file():
        raise FileNotFoundError(mask_source)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("--gt-video needs a new or empty --output-dir")
    if not args.prepare_only:
        validate_inference_assets(
            args.model_root or DEFAULT_MODEL_ROOT,
            args.weights or DEFAULT_LORA,
        )

    dataset_root = output_dir / "dataset"
    dataset_root.mkdir(parents=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir()
    clips = [
        prepare_video(
            video, dataset_root, is_long=is_long,
            start_frame=args.start_frame, prompt=args.prompt,
            clip_id=f"clip{index:04d}" if len(videos) > 1 else "clip",
        )
        for index, video in enumerate(videos, 1)
    ]
    metadata = write_dataset_index(dataset_root, clips, args.start_frame)
    if args.tool_mask is not None:
        clip = clips[0]
        save_provided_mask(mask_source, clip.mask, clip.source_size)
    else:
        manifest = dataset_root / "segmentation.json"
        atomic_json_dump(
            [{"image": str(clip.first_frame), "output": str(clip.mask)} for clip in clips],
            manifest,
        )
        run_script(
            "segment_tool.py",
            ["--manifest", manifest, "--checkpoint", mask_source],
            log_dir / "segmentation.log",
            gpu=args.gpu,
        )
    for clip in clips:
        check_tool_mask(clip.mask)

    reference_tracks = output_dir / "reference-tracks"
    reference_args = [
        "--metadata", metadata, "--dataset-root", dataset_root, track_input, dataset_root,
        "--output-dir", reference_tracks, "--checkpoint", checkpoint,
    ]
    if args.cotracker_root is not None:
        reference_args += ["--cotracker-root", args.cotracker_root]
    if not is_long:
        reference_args.append("--extract-reference")
    run_script(track_script, reference_args, log_dir / "reference_tracks.log", gpu=args.gpu)
    for clip in clips:
        install_reference_tracks(reference_tracks, dataset_root, clip.sample, is_long)

    if args.prepare_only:
        print(f"Reference dataset saved to {dataset_root}")
        return 0

    prediction_root = output_dir / "predictions"
    generation_args = [
        "--metadata", metadata, "--dataset-root", dataset_root,
        "--output-dir", prediction_root,
    ]
    for flag, value in (
        ("--model-root", args.model_root), ("--weights", args.weights),
        ("--seed", args.seed), ("--num-inference-steps", args.num_inference_steps),
    ):
        if value is not None:
            generation_args += [flag, value]
    run_script("generate_predictions.py", generation_args, log_dir / "generation.log", gpu=args.gpu)
    print(f"Predictions saved to {prediction_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
