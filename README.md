# Reference-Centered Spectral Signature (RCSS) for Detecting Synthetic 3D Brain MRI

![Pipeline](img/PIPELINE.png)

Official PyTorch implementation of **"Reference-Centered Spectral Signature for Detecting Synthetic 3D Brain MRI"** (*Under Review for MIDL 2027*).

**Authors:** Riccardo Raciti, Francesco Guarnera, Francesco Rundo, Luca Guarnera\*, Sebastiano Battiato\*  
*Department of Mathematics and Computer Science, University of Catania, Italy*

---

## Overview

Modern 3D generative models—such as **MAISI-v2**, **Med-DDPM**, and **SuperSynth**—can synthesize highly realistic volumetric brain MRI scans that challenge visual inspection and raise provenance and clinical-integrity concerns.

This repository implements the **Reference-Centered Spectral Signature (RCSS)** framework for 3D volumetric medical deepfake detection:
1. **3D Spectral Representation (`LogPSD`):** Each MNI152-registered 3D magnitude MRI volume ($182 \times 218 \times 182$) is transformed via an orthonormal 3D DFT with 3D `fftshift` centering into its image-derived log-power spectrum, $\tilde{P} = \ln(1 + |\hat{V}|^2)$.
2. **Authentic Reference Centering (`RCSS`):** An empirical cohort reference $\tilde{P}_{\mathrm{global}}$ is estimated exclusively from authentic training scans and subtracted from each volume's spectrum, $\mathrm{RCSS}_i = \tilde{P}_i - \tilde{P}_{\mathrm{global}}$, expressing every scan as deviations from the authentic training cohort.
3. **Volumetric Classification (`MLP-Mixer3D` & `MLP-Mixer-CH`):** High-dimensional 3D spectral residuals are modeled with a volumetric MLP-Mixer (patch size $P = 16$, padded to $192 \times 224 \times 192$, $L = 2{,}016$ tokens) paired with either a linear head or a bias-free normalized cosine classification head ($s = 30$), alongside 3D CNN baselines (ResNet-18, ShuffleNetV2, MobileNetV2).

---

## Datasets

![Dataset Visualization](img/Dataset.png)

* **Authentic Cohort (1,200 T1-weighted 3D brain MRI scans, 687 unique subjects):** Collected from [ADNI](https://adni.loni.usc.edu/) (1,128 scans) and [PPMI](https://www.ppmi-info.org/) (72 scans), balanced across 3 manufacturers and 6 scanner models (200 scans each):
  * **GE:** SIGNA EXCITE, SIGNA HDx
  * **Philips:** Achieva, Intera
  * **Siemens:** TrioTim, Verio
* **Synthetic Cohorts:** Generated across three paradigms—unconditional rectified flow (**MAISI-v2**), segmentation-conditioned 3D diffusion (**Med-DDPM**), and image-to-image resampling/contrast synthesis (**SuperSynth**, $\text{SS}_R$ and $\text{SS}_S$).
* **Open-Set Unseen-Scanner Cohort (118 scans):** Authentic scans from held-out scanner models excluded from training and validation (40 GENESIS SIGNA, 38 MR 7700, 40 Symphony).

*Note: Authentic clinical scans from ADNI and PPMI cannot be redistributed directly and must be obtained through their respective data access portals.*

---

## Repository Structure

```text
RCSS/
├── environment.yml        # Conda environment specification (Python 3.9, PyTorch, MONAI, CUDA 12.4)
├── img/
│   ├── PIPELINE.png       # Overview of the RCSS pipeline
│   └── Dataset.png        # Spatial MRI, LogPSD, and RCSS examples across scanners and generators
└── src/
    ├── basic_resnet.py    # 3D CNN backbones (ResNet-18, ShuffleNetV2, MobileNetV2)
    ├── model.py           # Volumetric MLP-Mixer3D, cosine-head MLP-Mixer-CH, and CNN wrappers
    ├── dataset.py         # PyTorch/MONAI datasets for spatial MRI, LogPSD/RCSS, and auxiliary tasks
    └── trainer.py         # Training and evaluation loops with early stopping, metrics, and WandB logging
```

### Mapping Between Paper Terminology and Code Classes
* **RCSS / LogPSD Real-vs-Synthetic Dataset:** `RealFake_KSpace_Dataset` in `src/dataset.py` (`use_global_subtraction=True` for RCSS, `False` for uncentered LogPSD, `kspace=False` for spatial MRI).
* **MLP-Mixer3D (Linear Head):** `KSpaceMLPMixer3D` in `src/model.py`.
* **MLP-Mixer-CH (Normalized Cosine Head, s = 30):** `KSpaceMLPMixer3D_ArcFace` in `src/model.py` (invoked without labels during binary training in `RealFakeTrainer`, returning the bias-free scaled cosine logit $`s \frac{\mathbf{z}^\top \mathbf{w}_{\cos}}{\lVert \mathbf{z} \rVert_2 \lVert \mathbf{w}_{\cos} \rVert_2}`$).
* **3D CNN Baselines:** `SpatialMRIClassifier` / `KSpaceMRIClassifier` (3D ResNet-18), `MobileNetMRIClassifier` (3D MobileNetV2), and `ShuffleNetMRIClassifier` (3D ShuffleNetV2) in `src/model.py` and `src/basic_resnet.py`.
* **Trainers:** `RealFakeTrainer` (primary cross-dataset and single-manufacturer detection), `KSpaceModelTrainer` (six-class scanner reference ablation), and `GenderModelTrainer` (leave-one-manufacturer-out auxiliary task) in `src/trainer.py`.

---

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/Raciti/RCSS.git
   cd RCSS
   ```

2. Create the Conda environment:
   ```bash
   conda env create -f environment.yml
   ```

3. Activate the environment:
   ```bash
   conda activate kprint
   ```

---

## Citation

If you use this code or find our work useful, please cite:

```bibtex
@misc{raciti2026rcss,
  title         = {Reference-Centered Spectral Signature for Detecting Synthetic 3D Brain {MRI}},
  author        = {Raciti, Riccardo and Guarnera, Francesco and Rundo, Francesco and Guarnera, Luca and Battiato, Sebastiano},
  year          = {2026},
  eprint        = {2607.29541v3},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2607.29541v3}
}
```
