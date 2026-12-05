"""Load the local Wan model and SurgHorizon LoRA used by both generators."""

import sys
from pathlib import Path

from common import REPO_ROOT


DEFAULT_MODEL_ROOT = REPO_ROOT / "weights/wan"
DEFAULT_LORA = REPO_ROOT / "weights/surghorizon-v1.safetensors"


def _ensure_repo_on_path() -> None:
    repo = str(REPO_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)


def validate_inference_assets(model_root: Path, weights: Path) -> tuple[Path, Path]:
    _ensure_repo_on_path()
    from surghorizon.backbone import validate_backbone

    model_root = model_root.expanduser().resolve()
    weights = weights.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing inference asset: {weights}")
    validate_backbone(model_root)
    return model_root, weights


def load_pipeline(model_root: Path, weights: Path):
    _ensure_repo_on_path()
    from surghorizon.backbone import load_backbone

    model_root, weights = validate_inference_assets(model_root, weights)
    pipe = load_backbone(model_root)
    pipe.load_lora(pipe.dit, str(weights), alpha=1)
    return pipe
