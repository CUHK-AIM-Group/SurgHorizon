#!/usr/bin/env python3
"""Generate 81- or 801-frame videos in overlapping 81-frame windows."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

from common import atomic_json_dump, load_samples, shard_samples
from inference import DEFAULT_LORA, DEFAULT_MODEL_ROOT, load_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--weights", type=Path, default=DEFAULT_LORA)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--chunk-size", type=int, choices=(81,), default=81)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, help="Override the manifest FPS (default 16)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def valid_existing_video(path: Path, expected_frames: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return sum(1 for _ in iio.imiter(path, plugin="FFMPEG")) == expected_frames
    except Exception:
        return False


def load_first_frame(
    path: Path, expected_size: tuple[int, int] = (512, 320)
) -> Image.Image:
    frames = iio.imiter(path, plugin="FFMPEG")
    try:
        first = next(frames, None)
    finally:
        frames.close()
    if first is None:
        raise ValueError(f"No frames decoded from {path}")
    image = Image.fromarray(np.asarray(first)).convert("RGB")
    if image.size != expected_size:
        raise ValueError(
            f"Expected {expected_size[0]}x{expected_size[1]} input video at {path}, "
            f"got {image.size[0]}x{image.size[1]}; resize the video and tracks to "
            f"{expected_size[0]}x{expected_size[1]} or use evaluation/generate_from_video.py."
        )
    return image


def main() -> int:
    args = parse_args()
    args.weights = args.weights.expanduser().resolve()
    args.metadata = args.metadata.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    samples = shard_samples(
        load_samples(args.metadata), args.shard_id, args.num_shards, args.max_samples
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"GENERATION_START shard={args.shard_id}/{args.num_shards} "
        f"samples={len(samples)} output={args.output_dir}",
        flush=True,
    )
    pipe = load_pipeline(args.model_root, args.weights)
    from surghorizon.utils.data import save_video

    completed = skipped = failed = 0
    records: list[dict[str, object]] = []
    started = time.time()
    for index, sample in enumerate(samples, 1):
        output_path = args.output_dir / sample.video_path
        temporary = output_path.with_name(
            f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}"
        )
        item_started = time.time()
        try:
            track_stem = args.dataset_root / sample.point_track
            track_np = np.load(f"{track_stem}_tracks.npy", allow_pickle=False)
            visibility_np = np.load(
                f"{track_stem}_visibility.npy", allow_pickle=False
            )
            if track_np.ndim == 3:
                track_np = track_np[None]
            if visibility_np.ndim == 2:
                visibility_np = visibility_np[None]
            if track_np.ndim != 4 or track_np.shape[-1] != 2 or visibility_np.shape != track_np.shape[:-1]:
                raise ValueError(f"Incompatible track and visibility shapes: {track_np.shape}, {visibility_np.shape}")
            total_frames = track_np.shape[1]
            if total_frames not in (81, 801):
                raise ValueError(f"Expected 81 or 801 trajectory frames, got {total_frames}")
            if (
                not args.overwrite
                and valid_existing_video(output_path, expected_frames=total_frames)
            ):
                skipped += 1
                print(f"[{index}/{len(samples)}] SKIP {sample.video}", flush=True)
                continue
            input_image = load_first_frame(args.dataset_root / sample.video_path)
            track = torch.from_numpy(track_np).to("cuda")
            visibility = torch.from_numpy(visibility_np).to("cuda")
            stride = args.chunk_size - 1
            generated = []
            current_reference = input_image
            for chunk_index, start in enumerate(range(0, total_frames - 1, stride), 1):
                end = start + args.chunk_size
                with torch.inference_mode():
                    chunk = pipe(
                        prompt=(
                            sample.prompt
                            or "The video captures close-up images of an endoscopic "
                            "procedure inside a human body."
                        ),
                        negative_prompt=(
                            "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，"
                            "画作，画面，静止，整体发灰，最差质量，低质量"
                        ),
                        reference_image=input_image,
                        first_image=current_reference,
                        track=track[:, start:end],
                        track_visibility=visibility[:, start:end],
                        num_frames=args.chunk_size,
                        height=320,
                        width=512,
                        seed=args.seed,
                        tiled=True,
                        num_inference_steps=args.num_inference_steps,
                        cfg_scale=args.cfg_scale,
                    )
                generated.extend(chunk if start == 0 else chunk[1:])
                current_reference = chunk[-1]
                print(
                    f"[{index}/{len(samples)}] {sample.video} "
                    f"chunk={chunk_index} frames={end}/{total_frames}",
                    flush=True,
                )
            if len(generated) != total_frames:
                raise ValueError(
                    f"Generated {len(generated)} frames, expected {total_frames}"
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fps = args.fps if args.fps is not None else (sample.fps or 16.0)
            save_video(generated, str(temporary), fps=fps, quality=5)
            os.replace(temporary, output_path)
            seconds = time.time() - item_started
            completed += 1
            records.append(
                {
                    "video": sample.video,
                    "frames": total_frames,
                    "chunks": chunk_index,
                    "seconds": seconds,
                    "ok": True,
                }
            )
            print(
                f"[{index}/{len(samples)}] OK {sample.video} seconds={seconds:.2f}",
                flush=True,
            )
            del track, visibility, generated, chunk
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            failed += 1
            records.append({"video": sample.video, "ok": False, "error": repr(exc)})
            print(f"[{index}/{len(samples)}] FAIL {sample.video}: {exc!r}", flush=True)

    report = {
        "weights": str(args.weights),
        "metadata": str(args.metadata),
        "dataset_root": str(args.dataset_root),
        "output_dir": str(args.output_dir),
        "chunk_size": args.chunk_size,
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
        / "_generation_logs"
        / f"generation_shard_{args.shard_id:02d}.json"
    )
    atomic_json_dump(report, report_path)
    print(
        f"GENERATION_DONE completed={completed} skipped={skipped} "
        f"failed={failed} report={report_path}",
        flush=True,
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
