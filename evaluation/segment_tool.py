#!/usr/bin/env python3
"""Segment instruments in RGB frames using the MONAI endoscopic tool model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_SEGMENTATION_CHECKPOINT = Path(__file__).resolve().parents[1] / "weights/tool-segmentation.pth"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path, help="JSON list of image and output paths")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SEGMENTATION_CHECKPOINT)
    args = parser.parse_args()
    if args.image is not None:
        if args.output is None:
            parser.error("--image requires --output")
        pairs = [(args.image, args.output)]
    else:
        if args.output is not None:
            parser.error("--manifest supplies each output path")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(manifest, list) or not manifest:
            parser.error("--manifest must contain at least one image-output pair")
        pairs = [(Path(item["image"]), Path(item["output"])) for item in manifest]

    import torch
    from monai.networks.nets import FlexibleUNet
    from monai.transforms import EnsureChannelFirst, LoadImage, Resize, ScaleIntensity
    from torch.nn.functional import interpolate

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlexibleUNet(
        in_channels=3, out_channels=2, backbone="efficientnet-b2",
        spatial_dims=2, pretrained=False, is_pad=False, pre_conv=None,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    model = model.to(device).eval()

    # Match MONAI's bundle, including the PIL reader's x/y indexing.
    load_image = LoadImage(reader="PILReader", image_only=True)
    channel_first = EnsureChannelFirst(channel_dim=-1)
    resize = Resize((736, 480), mode="bilinear")
    scale = ScaleIntensity()
    with torch.inference_mode():
        for image_path, output_path in pairs:
            channels = channel_first(load_image(str(image_path)))
            original_shape = channels.shape[1:]
            model_input = scale(resize(channels)).unsqueeze(0).to(device)
            logits = model(model_input)
            logits = interpolate(logits, size=original_shape, mode="bilinear", align_corners=False)
            mask = logits.argmax(dim=1)[0].cpu().numpy().T
            Image.fromarray(mask.astype(np.uint8) * 255).save(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
