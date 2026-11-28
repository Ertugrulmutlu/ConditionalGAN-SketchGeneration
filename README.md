<div align="center">

# Conditional GAN — Sketch Generation

**Class-conditioned grayscale sketch synthesis with PyTorch and projection discriminators.**

![Python](https://img.shields.io/badge/Python-3.11%2F3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-cGAN-EE4C2C?logo=pytorch&logoColor=white)
![Output](https://img.shields.io/badge/Output-64%C3%9764%20grayscale-555555)
![Status](https://img.shields.io/badge/Status-experimental-blue)

[Architecture](#architecture) · [Experiment history](#experiment-history) · [Quick start](#quick-start) · [Training](#training-on-sketches) · [Evaluation](#evaluation-and-limitations) · [Technical article](https://dev.to/ertugrulmutlu/a-cgan-story-three-attempts-and-an-incomplete-ending-2a1b)

</div>

## Overview

Can a generative adversarial network learn both the visual structure of hand-drawn objects and control over the requested object category? This repository documents three attempts at conditional sketch generation, progressing from a concatenation-based GAN to a deeper generator and a spectrally normalized projection discriminator.

The project is an experimental learning record, not a released pretrained sketch generator. Historical scripts and architectures remain available; the new root-level trainer provides a coherent 64×64 workflow without changing their model weights or network definitions.

| Task | Implementation |
| --- | --- |
| Input | Class-labeled sketch images (ImageFolder layout) |
| Output | 64×64, single-channel images in the improved model |
| Conditioning | Learned embeddings of class IDs |
| Latent space | Gaussian noise; configurable dimensionality |
| Adversarial model | Projection discriminator with spectral normalization |
| Training | PyTorch, Adam, BCEWithLogitsLoss |
| Artifacts | Sample grids, configuration, losses and state dictionaries |

## Architecture

```mermaid
flowchart LR
    Z[Gaussian noise z] --> C[Concatenate]
    Y[Class ID y] --> E[Learned embedding]
    E --> C
    C --> G[Transposed-convolution generator]
    G --> F[Generated 64x64 sketch]
    R[Real 64x64 sketch] --> D[Projection discriminator]
    F --> D
    Y --> D
    D --> L[Adversarial logits and BCE loss]
```

### Generator

The improved generator embeds each class into a vector of length `z_dim`. The noise and label embedding are concatenated, then progressively upsampled using transposed convolutions. Batch normalization and ReLU appear in the intermediate blocks; `Tanh` produces values in `[-1, 1]`.

| Stage | Spatial size | Channels |
| --- | --- | --- |
| Noise + class embedding | 1×1 | 2 × z_dim |
| Transposed convolution 1 | 4×4 | 8 × f |
| Transposed convolution 2 | 8×8 | 4 × f |
| Transposed convolution 3 | 16×16 | 2 × f |
| Transposed convolution 4 | 32×32 | f |
| Output | 64×64 | 1 |

### Projection discriminator

The discriminator extracts a feature vector from the image and combines its unconditional score with an inner product between the features and learned class embedding. Spectral normalization is applied to its convolutional layers. Unlike the classic discriminator, it returns one unbounded logit per image.

$$D(x,y)=u^T\phi(x)+b+\langle e(y),\phi(x)\rangle$$

Here $\phi(x)$ is the image feature vector and $e(y)$ is the discriminator's class embedding. The generator learns to increase the discriminator's score for generated images. The discriminator learns to separate real and generated samples using binary cross-entropy on logits.

## Experiment history

| Attempt | Architecture / changes | Historical script |
| --- | --- | --- |
| 1 — Baseline | Concatenation conditioning, z=100, feature width 64, BCE | [trains/train.py](trains/train.py) |
| 2 — Continued training | Same architecture, asymmetric learning rates, real-label smoothing, weights from epoch 15 | [trains/train_2.py](trains/train_2.py) |
| 3 — Improved | 64×64 generator, projection discriminator, spectral normalization, clipping | [trains/improved/train.py](trains/improved/train.py) |
| 3 — Larger variant | z=512, feature width 256, offline/online augmentation, label smoothing, instance noise and LR scheduling | [trains/improved/train_2.py](trains/improved/train_2.py) |

These are historical configurations, not a controlled ablation with verified numerical results. The classic generator produces 32×32 images while its training scripts resize real sketches to 64×64; its discriminator is spatial rather than a single-logit classifier. The original scripts also import `model.*` although the repository uses `models/` and `models/İmproved/` (capital dotted I). They are preserved as archival code, not recommended entry points. The larger variant has no measured VRAM requirement; use smaller configurable settings first.

## Quick start

Use Python 3.11 or 3.12. Clone the repository and work from its root.

```bash
git clone https://github.com/Ertugrulmutlu/ConditionalGAN-SketchGeneration.git
cd ConditionalGAN-SketchGeneration
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS, use `source .venv/bin/activate` instead.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train_cgan.py --smoke --output runs/smoke
```

For CUDA training, install matching PyTorch and torchvision wheels following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) before installing the remaining requirements; the pinned pair preserves the historical versions. Check availability with `python -c "import torch; print(torch.cuda.is_available())"`.

The smoke run uses two synthetic random tensors and executes one CPU training batch, writes a checkpoint and a sample grid. It needs no dataset or GPU, and its images are **not meaningful sketches**. Output directories must not already exist. Use another path for repeated runs.

## Training on sketches

The original project references the TU Berlin sketch dataset associated with the ClassifySketch project (Eitz et al.). The dataset and pretrained weights are not included. Obtain a copy with appropriate usage rights and organize the rasterized images into class folders:

```text
png/
├── apple/
│   ├── sketch_001.png
│   └── sketch_002.png
└── bicycle/
    ├── sketch_001.png
    └── sketch_002.png
```

These folder names are examples only. ImageFolder sorts class names and assigns numeric IDs; the new trainer records the exact mapping in its configuration. Images are converted to grayscale, resized, center-cropped, and normalized to `[-1,1]`.

```bash
python train_cgan.py --data png --output runs/projection-baseline --epochs 10 --batch-size 16 --z-dim 100 --features 32
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `--data` | `png` | Class folders |
| `--epochs` | 10 | Training epochs |
| `--batch-size` | 16 | Images per batch |
| `--z-dim` | 100 | Noise and generator embedding size |
| `--features` | 32 | Base feature width for both models |
| `--seed` | 42 | PyTorch random seed (not a cross-device determinism guarantee) |
| `--device` | auto | CPU or CUDA |
| `--max-batches` | all | Optional per-epoch batch limit |
| `--output` | required | New run directory |

The new trainer uses real target 0.9 and fake target 0, with Adam learning rates 0.0006 for the generator and 0.0001 for the discriminator. It is a streamlined baseline, not an exact replay of the archived larger experiment; augmentation, clipping and scheduling are not enabled in this entry point. The old `data_augment.py` is available for historical offline augmentation; keep augmented copies out of held-out evaluation splits.

Each run stores `config.json`, `losses.json`, `checkpoint.pt` and fixed-noise sample grids named `epoch_*.png` (up to 16 classes). The checkpoint stores both model state dictionaries and class metadata, not optimizer state; exact training resume is not implemented.

## Generate sketches

Use a checkpoint produced by the new trainer and a class name from its `config.json`:

```bash
python generate_cgan.py --checkpoint runs/projection-baseline/checkpoint.pt --class-name apple --count 8 --output runs/projection-baseline/apple.png
```

Generation runs on CPU in evaluation mode. Only load checkpoints you trust; this script uses PyTorch's weights-only loader. The output path must be new. A smoke checkpoint can be used to verify this command with `--class-name synthetic-0`, but its output is not evidence of learned sketch synthesis.

## Evaluation and limitations

The historical [visual evaluation script](evaluate_diversity_and_control.py) compares different noise vectors for the same label and identical noise across different labels. It assumes five classes and specific checkpoints from epochs 9 and 10; these files are not included. The old Tkinter preview (`test.py`) likewise requires an external classic checkpoint and dataset. Neither is the recommended new inference path.

| Evaluation question | Suggested method |
| --- | --- |
| Does the generator respect the label? | Independent sketch classifier or human-rated class agreement |
| Does changing noise produce meaningful diversity? | Fixed-label sample grids, feature-space diversity, duplicate checks |
| Does the model cover all classes? | Per-class evaluation on independent real sketches |
| Does it generalize? | Separate source-level held-out data before augmentation |
| Is training stable? | Loss traces alongside visual inspection and multiple seeds |

There are no committed checkpoints, loss curves, sample images or quantitative generation-quality results. GAN loss alone cannot establish fidelity or conditional accuracy. No FID, diversity score, class accuracy or GPU benchmark is claimed. The six regression tests check tensor dimensions, range, label/noise sensitivity, finite training losses and checkpoint-compatible state loading; they do not measure semantic learning or image quality.

## Repository structure

```text
.
├── models/
│   ├── generator.py                   # Classic architecture
│   ├── discriminator.py
│   └── İmproved/                       # 64×64 projection GAN
│       ├── generator.py
│       └── discriminator.py
├── trains/                            # Historical training experiments
├── data_augment.py                    # Historical offline augmentation
├── evaluate_diversity_and_control.py  # Historical visual checks
├── test.py                            # Historical Tkinter preview
├── train_cgan.py                      # Configurable training / smoke run
├── generate_cgan.py                   # Checkpoint-based inference
├── tests/test_models.py
└── requirements.txt
```

## Further reading

- [A cGAN story: three attempts and an incomplete ending](https://dev.to/ertugrulmutlu/a-cgan-story-three-attempts-and-an-incomplete-ending-2a1b) — the original experiment narrative.
- [PyTorch](https://pytorch.org/) — framework and installation documentation.

Created by Ertuğrul Mutlu. No standalone license was found in the original repository; confirm reuse permissions before redistribution. Dataset and model rights may differ from source-code rights.
