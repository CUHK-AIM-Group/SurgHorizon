#!/usr/bin/env python3
"""Score generated videos with VBench Motion Smoothness."""

from __future__ import annotations

import argparse
import os
import sys
from collections import OrderedDict
from pathlib import Path
from statistics import mean

from common import REPO_ROOT, atomic_json_dump, load_samples, shard_samples


DEFAULT_AMT_CHECKPOINT = REPO_ROOT / "weights/amt-s.pth"
DEFAULT_VBENCH_ROOT = REPO_ROOT / "third_party/vbench"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--amt-checkpoint", type=Path, default=DEFAULT_AMT_CHECKPOINT)
    parser.add_argument(
        "--vbench-root", type=Path, default=DEFAULT_VBENCH_ROOT,
        help="Override the bundled VBench source directory",
    )
    parser.add_argument("--max-samples", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = args.amt_checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"AMT-S weights not found: {checkpoint}")
    vbench_root = args.vbench_root.expanduser().resolve()
    if not (vbench_root / "vbench" / "motion_smoothness.py").is_file():
        raise FileNotFoundError(f"VBench source not found in {vbench_root}")
    sys.path.insert(0, str(vbench_root))

    import torch
    import vbench
    from vbench.motion_smoothness import MotionSmoothness

    samples = shard_samples(load_samples(args.metadata), 0, 1, args.max_samples)
    config = Path(vbench.__file__).parent / "third_party/amt/cfgs/AMT-S.yaml"
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        metric = MotionSmoothness(str(config), str(checkpoint), "cuda")

    detailed = []
    for sample in samples:
        video = args.prediction_root.expanduser() / sample.video_path
        score = float(metric.motion_score(str(video)))
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid Motion Smoothness score for {sample.video}: {score}")
        detailed.append({"video": sample.video, "motion_smoothness": score})
        print(f"{sample.video} motion_smoothness={score:.8f}", flush=True)

    summary = {
        "n_samples": len(detailed),
        "interpolation_model": "AMT-S",
        "motion_smoothness": mean(row["motion_smoothness"] for row in detailed),
    }
    atomic_json_dump(detailed, args.output_dir / "motion_smoothness_detailed.json")
    atomic_json_dump(summary, args.output_dir / "motion_smoothness_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
