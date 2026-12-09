<h1 align="center">Field Converter: Geometry-Initialized Temporal Residual Refinement for World-Grounded Player Pose Estimation from Soccer Broadcasts </h1>

<p align="center">
  Simon Khan<sup>1,2</sup> &nbsp;&middot;&nbsp;
  Laurent Gajny<sup>1</sup> &nbsp;&middot;&nbsp;
  Jennyfer Lecompte<sup>2</sup> &nbsp;&middot;&nbsp;
  Sébastien Laporte<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Institut de Biomécanique Humaine Georges Charpak (IBHGC), Arts et Métiers ParisTech, Paris, France<br>
  <sup>2</sup>French Football Federation (FFF), Clairefontaine-en-Yvelines, France
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.10498"><img src="https://img.shields.io/badge/Preprint-arXiv-B31B1B" alt="Preprint on arXiv"></a>
  <a href="https://huggingface.co/KhanSimon/field_converter"><img src="https://img.shields.io/badge/Model-Hugging%20Face-FFD21E" alt="Model on Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="Broadcast actions, camera-relative player poses, and their reconstruction in a common metric field coordinate system.">
</p>

<p align="center"><em>
From monocular broadcast video to world-grounded 3D player pose. Left: three actions observed in the broadcast and their corresponding camera-relative, self-centered 3D poses. Right: the same reconstructed poses localized in a common metric field coordinate system, where their positions can be directly related to the pitch and to one another.
</em></p>

## Qualitative results

<p align="center">
  <img src="assets/combined.gif" alt="Five world-grounded pose estimates from the same broadcast clip, with ground truth in red and estimates in orange and blue." style="width: 100%; max-width: 100%; height: auto;">
</p>
<p align="center"><em>
Five world-grounded pose estimates from the same broadcast clip. Ground truth is shown in red, and estimates are shown in orange and blue.
</em></p>

## Overview

Field Converter localizes camera-relative 3D player poses in a shared, metric soccer-field coordinate system. Given synchronized player tracks, calibrated cameras, image-space keypoints, and self-centered 3D poses, it first obtains a geometry-based estimate of each player's root translation. A non-causal temporal model then predicts a residual correction before the relative skeleton is reconstructed in camera coordinates and transformed into the world frame.

Two pretrained temporal variants accompany the paper.

- **Field Converter-TCN** uses a 41-frame temporal convolutional network with approximately 1.28 million parameters.
- **Field Converter-Transformer** uses a 41-frame Transformer encoder with approximately 1.25 million parameters.

Both models operate at **50 FPS**. Supply player tracks, camera calibration, and relative pose estimates from upstream tools. For 2D and 3D poses, see [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body).

## Method

<p align="center">
  <img src="assets/pipeline.png" alt="Field Converter geometry initialization, temporal residual refinement, and camera-to-world reconstruction pipeline.">
</p>

<p align="center"><em>
Proposed Field Converter method. First, a geometry-based initialization estimates the player root from the calibrated camera, the relative 3D pose, and a ray-ground intersection. Second, a temporal model predicts a residual correction using pose, image, camera, and geometric cues. Finally, the refined root anchors the relative skeleton in camera coordinates before transformation to the common world coordinate system.
</em></p>

For each player and frame, the initialization intersects the camera ray passing through the lowest valid keypoint with the pitch plane. The temporal network receives pose, bounding-box, camera, projected-pitch, and geometric features and estimates a normalized root residual. Overlapping temporal windows are averaged to produce dense predictions.

The portable model configurations are:

- [`configs/paper/field_converter_tcn.yaml`](configs/paper/field_converter_tcn.yaml)
- [`configs/paper/field_converter_transformer.yaml`](configs/paper/field_converter_transformer.yaml)

## Results

The table reports mean errors on the held-out `ENG_FRA` match, comprising 15 broadcast sequences. Lower is better.

| Method | Temporal window | Root Error (cm) ↓ | Global MPJPE (cm) ↓ | Reprojection Error (px) ↓ |
|---|---:|---:|---:|---:|
| Geometry initialization | – | 48.58 | 48.36 | 5.39 |
| **Field Converter-TCN** | 41 frames | **10.12** | **13.20** | 3.49 |
| **Field Converter-Transformer** | 41 frames | 11.04 | 13.21 | **3.43** |

Global MPJPE is evaluated after transforming the reconstructed skeletons into the common world coordinate system. Reprojection error is measured in image pixels.

## Getting Started

### Tested environment

The code was tested with:

- Linux;
- Python 3.11.15;
- PyTorch 2.6.0;
- CUDA 12.4;
- NumPy 2.4.4.

Experiments were run on a single NVIDIA L40S GPU with 48 GB of VRAM.

### Installation

Clone the repository and create the tested environment:

```bash
git clone https://github.com/KhanSimon/field_converter.git
cd field_converter

conda create -n field-converter python=3.11 -y
conda activate field-converter
```

Install the CUDA 12.4 build of PyTorch, then install Field Converter in editable mode:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
```

Check the installation:

```bash
python -c "import torch, field_converter; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Data

Obtain the dataset and broadcast videos separately under their respective access and usage conditions. The [FIFA Skeletal Tracking Starter Kit](https://github.com/FIFA-Skeletal-Light-Tracking-Challenge/FIFA-Skeletal-Tracking-Starter-Kit-2026) describes the expected data organization.

Training assumes that the consolidated features, normalization statistics, split definition, and geometry-based root initialization have already been prepared:

```text
data/
├── features_normalized/
│   ├── normalization_stats.npz
│   ├── split.json
│   ├── train/<sequence>.npz
│   ├── valid/<sequence>.npz
│   └── test/<sequence>.npz
├── root_init_cam_normalized/
│   ├── train/<sequence>.npy
│   ├── valid/<sequence>.npy
│   └── test/<sequence>.npy
└── pitch_points.txt
```

The supplied model configurations use these default paths. Change `data_dir` and `root_init_dir` in the YAML files if the prepared data are stored elsewhere.

## Training

Train the TCN:

```bash
python -m field_converter.training.train_root_tcn \
  --config configs/paper/field_converter_tcn.yaml
```

Train the Transformer:

```bash
python -m field_converter.training.train_root_transformer \
  --config configs/paper/field_converter_transformer.yaml
```

Each run saves the following artifacts:

```text
outputs/
├── checkpoints/<run_name>/
│   ├── best.pt
│   └── last.pt
└── eval_reports/<run_name>/
    ├── config_used.yaml
    ├── train_log.csv
    └── train_summary.json
```

Evaluate the best checkpoints:

```bash
python -m field_converter.training.evaluate_root_tcn \
  --config configs/paper/field_converter_tcn.yaml \
  --checkpoint best

python -m field_converter.training.evaluate_root_transformer \
  --config configs/paper/field_converter_transformer.yaml \
  --checkpoint best
```

Metrics are written to `outputs/eval_reports/<run_name>/metrics.json`, and dense predictions are saved under `outputs/predictions/<run_name>/`.

## Inference

Pretrained weights are available on [Hugging Face](https://huggingface.co/KhanSimon/field_converter). Use the training configuration that matches your checkpoint.

### Required inputs

Inference starts from synchronized, precomputed player observations and calibrated cameras. Set `--source-fps` to the input sampling rate so the pipeline can resample observations to the paper models' **50 FPS** timeline.

```text
data/data_inference/
├── boxes/<sequence>.npy
├── cameras/<sequence>.npz
├── skel_2d/<sequence>.npy
├── skel_3d_relative/<sequence>.npy
└── frames/<sequence>/*.jpg        # optional; used only for source frame numbers
```

For a sequence with `T` frames and `N` tracked players:

| Input | Expected shape | Description |
|---|---|---|
| `boxes/<sequence>.npy` | `(T, N, 4)` or `(N, T, 4)` | Player boxes in pixel-space `xyxy` format. |
| `skel_2d/<sequence>.npy` | `(T, N, 25, 2)` or `(N, T, 25, 2)` | Image-space joints in pixels. |
| `skel_3d_relative/<sequence>.npy` | `(T, N, 25, 3)` or `(N, T, 25, 3)` | Camera-relative, self-centered 3D joints in metres. |
| `cameras/<sequence>.npz` | per-frame arrays | Calibrated camera parameters `K`, `R`, `t`, and optionally `k`. |

The camera archive must contain `K` with shape `(T, 3, 3)`, `R` with shape `(T, 3, 3)`, and `t` with shape `(T, 3)`. Radial distortion coefficients `k` with shape `(T, D)`, where `D >= 2`, are optional; only `k1` and `k2` are used. The camera convention is:

```text
X_cam = X_world @ R.T + t
```

All inputs must share the same timeline and player ordering. Time-major arrays `(T, N, ...)` are recommended. The canonical pitch geometry is read from `data/pitch_points.txt`.

### Camera domain

The models were trained with a centered FIFA field coordinate system close to 105 m × 68 m, with field length along `x`, width along `y`, and the pitch plane at `z = 0`. The camera centers observed during training were:

| Axis | Training range | Mean ± standard deviation |
|---|---:|---:|
| `x` | `[-0.128, 0.323] m` | `0.112 ± 0.120 m` |
| `y` | `[-88.155, -66.729] m` | `-75.181 ± 6.200 m` |
| `z` | `[11.765, 19.039] m` | `16.459 ± 2.102 m` |

Cameras far outside these ranges, or data expressed with a different field scale, origin, or calibration convention, are outside the training distribution and may reduce accuracy.

### Run inference

Run the locally trained TCN checkpoint:

```bash
python -m field_converter.inference \
  --model-type tcn \
  --config configs/paper/field_converter_tcn.yaml \
  --checkpoint outputs/checkpoints/field_converter_tcn/best.pt \
  --input-dir data/data_inference \
  --sequence SEQUENCE_NAME \
  --source-fps 50 \
  --target-fps 50
```

Run the locally trained Transformer checkpoint:

```bash
python -m field_converter.inference \
  --model-type transformer \
  --config configs/paper/field_converter_transformer.yaml \
  --checkpoint outputs/checkpoints/field_converter_transformer/best.pt \
  --input-dir data/data_inference \
  --sequence SEQUENCE_NAME \
  --source-fps 50 \
  --target-fps 50
```

Repeat `--sequence` to process several sequences, or omit it to process every complete sequence in the input directory.

### Temporal smoothing

Use `--inference-stride` to set the spacing between inference windows. An
`--inference-config` profile can also set frame rates, stride, smoothing, and
the output directory. The supplied Ekstraklasa profile resamples 25 FPS inputs
to 50 FPS, uses stride 5, and applies a 2 Hz Butterworth filter. [Inference profile](configs/inference/ekstraklasa_smooth.yaml)

To apply a filter to a saved prediction bundle, provide its NPZ and a new output directory.

```bash
python -m field_converter.inference.postprocess \
  --input outputs/predictions/inference/field_converter_tcn/SEQUENCE_NAME/predictions.npz \
  --output-dir outputs/predictions/inference_smoothed/field_converter_tcn/SEQUENCE_NAME \
  --smoothing-config configs/inference/butterworth_2hz.json
```

Filtering operates on root translations in world metres and preserves the relative
pose. Saved bundles retain the raw and filtered roots for comparison. For filter
settings, timestamps, reset masks, and Slurm wrappers, see the [inference guide](scripts/inference/README.md).

### Inference outputs

```text
outputs/predictions/inference/<run_name>/<sequence>/
├── predictions.npz
├── root_predictions.csv
└── summary.json
```

`predictions.npz` contains dense `(N, T, ...)` arrays, including the refined roots in camera coordinates (`root_pred_m`), roots in metric field coordinates (`root_world_pred_m`), reconstructed 3D joints, 2D projections, geometry-based initializations, camera parameters, validity masks, and timing metadata. Invalid or uncovered player-frame positions are stored as `NaN`.

Unless `--no-save-intermediate` is passed, preprocessing artifacts are also saved under `data/data_inference/{features,features_normalized,ground_intersection,root_init_cam,root_init_cam_normalized}/`.

## Tests

From the repository root, run the unit tests with the installed Python environment.
The suite uses synthetic inputs and simulates Slurm submissions.

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m unittest discover -s tests
```

## Experiments

Adjust the data paths and Slurm settings for your environment before submitting jobs.

- Compare MLP, TCN, and Transformer on five held-out matches using a shared feature schema and root loss, validation-only hyperparameter selection, and three paired seeds. The campaign also evaluates translation-only smoothing. [Matched comparison](scripts/comparison/README.md)
- Evaluate changes to temporal features, positional encoding, and the windowing policy with staged validation. [Temporal improvement campaign](scripts/temporal_campaign/README.md)
- Compare geometry-based and learned root refinement with fixed relative poses and a shared 50 Hz timeline. [Root refinement benchmark](scripts/root_refinement/README.md)
- Reconstruct 3D players from Ekstraklasa broadcast observations and export poses and mesh parameters to Parquet and Zarr. [Ekstraklasa-3D pipeline](experiments/ekstraklasa_3d/README.md)

The matched comparison campaign uses the `cv_train_clean` environment and
trains all models from scratch. Its initial Slurm allocation is capped at
480 GPU-hours. Preview the plan before submitting the campaign.

```bash
sbatch scripts/comparison/dry_run.sh
sbatch scripts/comparison/submit_campaign.sh
```

## Repository Structure

```text
field_converter/
├── assets/                     # Teaser and method figures
├── configs/                    # Paper, inference, and experiment settings
├── experiments/                # Benchmark and dataset workflows
├── scripts/                    # Training and Slurm entry points
├── src/field_converter/
│   ├── data_preparation/        # Feature construction and normalization
│   ├── evaluation/             # Metrics and visualizations
│   ├── geometry/               # Projection and coordinate transforms
│   ├── inference/              # Preprocessing and prediction on new sequences
│   ├── models/                 # MLP, TCN, and Transformer refiners
│   ├── postprocessing/         # Root translation filters and timing
│   └── training/               # Datasets, trainers, and evaluation entry points
├── tests/                      # Unit tests and cluster validation scripts
└── pyproject.toml
```

## Limitations

- Field Converter requires reliable player tracks, calibrated cameras, and upstream 2D/3D pose estimates.
- Both temporal models use future and past context for offline processing.
- Accuracy may degrade for camera placements, field conventions, or image statistics outside the training distribution.
