<h1 align="center">SurgHorizon: Long-Horizon Surgical World Modeling with Plausible Instrument-Tissue Dynamics</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2606.19889"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/Orion8537/SurgHorizon/tree/main/weights"><img src="https://img.shields.io/badge/Hugging%20Face-Model-yellow?logo=huggingface&amp;logoColor=black" alt="Model on Hugging Face"></a>
  <a href="https://huggingface.co/Orion8537/SurgHorizon/tree/main/examples"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-orange?logo=huggingface&amp;logoColor=black" alt="Dataset on Hugging Face"></a>
</p>

This repository is the official implementation of the paper **SurgHorizon: Long-Horizon Surgical World Modeling with Plausible Instrument-Tissue Dynamics**.

Scaling robot policy learning for autonomous surgery is challenging, as expert demonstrations are expensive and in vivo exploration poses substantial safety risks. Surgical world models address this by generating realistic, action-conditioned future frames from an initial observation, but existing methods exhibit two persistent failure modes: spatial interaction incoherence, where visible instrument contact fails to induce spatially consistent tissue deformation, and temporal fidelity collapse, where prediction errors compound across autoregressive rollouts and progressively corrupt visual quality. We present SurgHorizon, a surgical world model that mitigates both failures through two training recipes. Deformation Consistency Regularization extracts scene-point trajectories from training videos and enforces cross-frame coherence through latent contrastive learning, promoting plausible instrument-tissue dynamics. Drift Adaptation Training mitigates long-horizon drift by perturbing conditioning frames with online prediction residuals and photometric augmentations calibrated to long-horizon drift statistics, sustaining visual fidelity over extended rollouts. To enable rigorous evaluation, we further introduce SurgWorld-Bench, featuring diverse procedure types, long-range rollouts, and decoupled metrics for instrument-motion accuracy and tissue-response fidelity. Extensive experiments show that SurgHorizon consistently outperforms state-of-the-art methods across visual quality, temporal consistency, and interaction fidelity, with gains widening as the prediction horizon grows.

<p align="center">
  <img src="assets/overview.png" alt="Overview of SurgHorizon" width="100%">
</p>

## Environment Setup

Use Python 3.10+, PyTorch 2.6+, and a CUDA GPU with BF16 support. Install the project and evaluation dependencies from the repository root.

```bash
python -m pip install -e '.[eval]'
```

## Model Preparation

SurgHorizon uses a LoRA on the Wan2.1-Fun 1.3B Control backbone. Place the LoRA, base model, and evaluation weights under `weights/` using the default paths below.

```text
weights/
├── surghorizon-v1.safetensors
├── wan/
│   ├── DiffSynth-Studio/Wan-Series-Converted-Safetensors/
│   │   ├── models_t5_umt5-xxl-enc-bf16.safetensors
│   │   ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors
│   │   └── Wan2.1_VAE.safetensors
│   ├── PAI/Wan2.1-Fun-V1.1-1.3B-Control/
│   │   └── diffusion_pytorch_model.safetensors
│   └── Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/
├── cotracker/
│   ├── scaled_online.pth
│   └── scaled_offline.pth
├── amt-s.pth
└── tool-segmentation.pth
```

From the repository root, download the LoRA, backbone, tokenizer, and evaluation weights with the Hugging Face CLI.

```bash
# SurgHorizon LoRA weights
hf download Orion8537/SurgHorizon weights/surghorizon-v1.safetensors --local-dir .

# Wan2.1-Fun 1.3B Control weights
hf download noodlepop/Wan-Series-Converted-Safetensors models_t5_umt5-xxl-enc-bf16.safetensors models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors Wan2.1_VAE.safetensors --local-dir weights/wan/DiffSynth-Studio/Wan-Series-Converted-Safetensors

hf download alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control diffusion_pytorch_model.safetensors --local-dir weights/wan/PAI/Wan2.1-Fun-V1.1-1.3B-Control

hf download Wan-AI/Wan2.1-T2V-1.3B --include "google/umt5-xxl/*" --local-dir weights/wan/Wan-AI/Wan2.1-T2V-1.3B

# Evaluation and raw-video preprocessing weights
hf download facebook/cotracker3 scaled_online.pth scaled_offline.pth --local-dir weights/cotracker

hf download lalala125/AMT amt-s.pth --local-dir weights

hf download MONAI/endoscopic_tool_segmentation models/model.pt --local-dir weights && mv weights/models/model.pt weights/tool-segmentation.pth && rmdir weights/models
```

## Inference

### From pre-extracted tool trajectories

Download the SurgWorld-Bench data from the repository root.

```bash
hf download Orion8537/SurgHorizon --include "examples/*" --local-dir .
```

Generate predictions on the long-horizon set using the provided tool trajectories.

```bash
python evaluation/generate_predictions.py \
  --weights weights/surghorizon-v1.safetensors \
  --metadata examples/long-horizon/metadata.csv \
  --dataset-root examples/long-horizon \
  --output-dir outputs/long-horizon
```

### From ground-truth videos

Provide a video or folder and a new or empty output directory. The script segments the instruments in the first frame, tracks them across the video, and generates a video from the first frame and those tracks.

```bash
python evaluation/generate_from_video.py \
  --weights weights/surghorizon-v1.safetensors \
  --gt-video path/to/video-or-folder \
  --output-dir path/to/custom-output
```

## Metrics Evaluation

Evaluate the long-horizon predictions generated above.

```bash
python evaluation/launch_eval.py \
  --dataset-root examples/long-horizon \
  --metadata examples/long-horizon/metadata.csv \
  --prediction-root outputs/long-horizon \
  --output-dir outputs/long-horizon/metrics
```

### Custom dataset

**1. Prepare the reference data.** Skip this step if you already ran `generate_from_video.py` above, which saves the reference data under `path/to/custom-output/dataset/`.

```bash
python evaluation/generate_from_video.py \
  --gt-video path/to/gt-videos \
  --prepare-only \
  --output-dir path/to/custom-reference
```

**2. Compute metrics.** Ensure that the predicted videos under `--prediction-root` match the relative `video` paths listed in `metadata.csv`.

```bash
python evaluation/launch_eval.py \
  --dataset-root path/to/custom-reference/dataset \
  --metadata path/to/custom-reference/dataset/metadata.csv \
  --prediction-root path/to/predictions \
  --output-dir path/to/metrics
```

`launch_eval.py` writes `results/all_metrics.json` under `--output-dir`. The tool and tissue entries report Average Jaccard and the paper's Average Visible Position Accuracy (`average_pts_within_thresh`). Global scores are PSNR, SSIM, LPIPS, and VBench Motion Smoothness.

---

## Acknowledgments

This repository builds on the following open-source projects. We thank their contributors for sharing their work.

- [Wan](https://github.com/Wan-Video/Wan2.1)
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
- [MONAI](https://github.com/Project-MONAI/MONAI)
- [CoTracker](https://github.com/facebookresearch/co-tracker)
- [TAP-Vid](https://github.com/google-deepmind/tapnet)
- [VBench](https://github.com/Vchitect/VBench)

The code in this repository is licensed under [Apache-2.0](LICENSE), and third-party components retain their respective licenses. The released SurgHorizon model weights are for non-commercial, non-clinical research use only.

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@inproceedings{pan2026surghorizon,
  title     = {{SurgHorizon}: Long-Horizon Surgical World Modeling with Plausible Instrument-Tissue Dynamics},
  author    = {Pan, Wentao and Li, Wuyang and Liu, Shengyuan and Liu, Xinyu and Liu, Hengyu and Yuan, Yixuan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
