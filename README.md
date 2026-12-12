# Evaluating TruFor Forgery Localization Under Spatial Noise

**Author:** Majd Almakabi (ID: 1328603)

## Overview

This repository contains the experimental notebooks and results evaluating image forgery localization under **spatial noise**. Across five progressive experiments, this study investigates how different forms of label noise degrade localization accuracy and evaluates whether **Symmetric Cross-Entropy (SCE)** loss can improve robustness and recovery compared to standard **Cross-Entropy (CE)** loss.

## Experimental Suite Overview

* **Experiment 1 — Pilot Study (Pixel-Flip Noise):**

  * **Model:** Official pretrained **TruFor** (`trufor.pth.tar`).

  * **Noise Type:** Synthetic i.i.d. pixel-flip label noise (0%, 20%, and 40%) applied exclusively to training ground-truth masks.

  * **Goal:** Establish a pilot baseline comparing standard CE vs. SCE loss under unstructured pixel-level noise.

* **Experiment 2 — Official TruFor Under Mixed Spatial Noise:**

  * **Model:** Official pretrained **TruFor** (`trufor.pth.tar`).

  * **Noise Type:** Mixed spatial noise (combining dilation, erosion, and spatial shifts) applied to training masks.

  * **Goal:** Evaluate how realistic spatial boundary distortions affect official TruFor localization and test whether SCE improves robustness.

* **Experiment 3 — Custom Model Under Mixed & Individual Spatial Noise:**

  * **Model:** Custom forgery localization architecture.

  * **Noise Type:** Mixed spatial noise as well as isolated spatial perturbations (**dilation**, **erosion**, and **shift**).

  * **Goal:** Benchmark the custom model's sensitivity across both combined and individual spatial noise regimes using CE vs. SCE.

* **Experiment 4 — Official TruFor Under Dilation Noise:**

  * **Model:** Official pretrained **TruFor** (`trufor.pth.tar`).

  * **Noise Type:** **Dilation** noise (over-segmented / expanded forgery boundaries).

  * **Goal:** Isolate the impact of boundary expansion noise on official TruFor and assess SCE recovery.

* **Experiment 5 — Official TruFor Under Shift & Erosion Noise:**

  * **Model:** Official pretrained **TruFor** (`trufor.pth.tar`).

  * **Noise Type:** Spatial **shift** (misaligned masks) and **erosion** (under-segmented / shrunken forgery boundaries).

  * **Goal:** Evaluate official TruFor's localization resilience against boundary contraction and spatial offset errors.

## Core Methodology & Architecture

1. **Dataset & Preprocessing:**

   * **Source:** [FaceForensics++](https://github.com/ondyari/FaceForensics) (`Face2Face` manipulation, `c40` compression).

   * **Splitting:** Strict video-level splitting (Train / Validation / Test) to prevent frame-pair data leakage across splits.

   * **Noise Injection:** Applied strictly to training masks (i.i.d. pixel-flip in Experiment 1; spatial perturbations—mixed, dilation, erosion, and shift—in Experiments 2–5), while validation and test masks remain clean.

2. **Fine-Tuning & Loss Comparison:**

   * **Official TruFor Setup:** Keeps Noiseprint++ (`NP++`), `backbone`, `conf_head`, and `det_head` frozen while fine-tuning the localization `decode_head`.

   * **Loss Functions:** Directly compares standard **Cross-Entropy (CE)** against **Symmetric Cross-Entropy (SCE)** across clean and noisy training regimes.

3. **Evaluation & Outputs:**

   * Evaluated on held-out clean test frames using pixel-level localization metrics alongside side-by-side visual mask predictions rendered directly inside each notebook.

## Dataset Setup

Due to licensing restrictions and file size limits, raw video files are not hosted in this repository. To reproduce the experiments:

1. Request access and download the dataset using the official [FaceForensics++ Repository](https://github.com/ondyari/FaceForensics) (`download-FaceForensics.py`).
2. Download the **Face2Face** manipulated sequences (`c40` compression) along with their corresponding ground-truth **masks**.
3. Place the downloaded files in your Google Drive workspace under `/content/drive/MyDrive/CV_Forgery_Localization/` before running the notebooks.

## Environment & Setup

The experiments were configured to run on Google Colab (Tesla T4 GPU) using an isolated Python 3.10 environment compatible with TruFor and MMCV:

```bash
pip install -r requirements.txt
```

## Repository Contents

* `Experiment_1.ipynb` — Pilot study: Official TruFor under i.i.d. pixel-flip noise (CE vs. SCE).
* `Experiment_2.ipynb` — Official TruFor under mixed spatial noise (CE vs. SCE).
* `Experiment_3.ipynb` — Custom model under mixed spatial, dilation, erosion, and shift noise.
* `Experiment_4.ipynb` — Official TruFor under morphological dilation noise.
* `Experiment_5.ipynb` — Official TruFor under spatial shift and morphological erosion noise.
* `requirements.txt` — Python environment dependencies.
