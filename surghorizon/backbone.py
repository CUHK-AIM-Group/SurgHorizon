from pathlib import Path


def validate_backbone(model_root: Path) -> tuple[tuple[Path, ...], Path]:
    model_root = model_root.expanduser().resolve()
    converted = model_root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    control = model_root / "PAI/Wan2.1-Fun-V1.1-1.3B-Control"
    tokenizer = model_root / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    paths = (
        converted / "models_t5_umt5-xxl-enc-bf16.safetensors",
        control / "diffusion_pytorch_model.safetensors",
        converted / "Wan2.1_VAE.safetensors",
        converted / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors",
    )
    for path in (*paths, tokenizer / "spiece.model"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing backbone asset: {path}")
    return paths, tokenizer


def load_backbone(model_root: Path, device="cuda"):
    paths, tokenizer = validate_backbone(model_root)

    import torch
    from surghorizon.pipelines.surghorizon import (
        ModelConfig,
        SurgHorizonPipeline,
    )

    return SurgHorizonPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=str(path)) for path in paths],
        tokenizer_config=ModelConfig(path=str(tokenizer)),
    )
