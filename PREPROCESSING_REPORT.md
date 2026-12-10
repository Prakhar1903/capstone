# SIH26038 — Data Engineering & Fundus Preprocessing Report (Milestone M1)

**Project Title:** Explainable Diabetic Retinopathy Grading via Hybrid CNN-Transformer & Ordinal Optimization  
**Problem Statement:** SIH26038 — Explainable AI for Diabetic Retinopathy Screening in Rural India  
**Track:** Milestone M1 — Data Cleaning, High-Throughput Preprocessing & Mask Alignment Pipeline  
**Implementation Modules:** [`preprocess_pipeline.py`](file:///home/molester/capstone/preprocess_pipeline.py) & [`app.py`](file:///home/molester/capstone/app.py)

---

## 1. Executive Summary

Retinal fundus photographs collected across heterogeneous screening cameras (and across multi-center clinical benchmarks) suffer from severe illumination gradients, dark camera framing borders, off-center fields of view, defocus/motion blur, and duplicate/conflicting grading records. Without standardized preprocessing, deep neural networks overfit to camera artifacts and lighting rather than true diabetic retinopathy (DR) pathology.

This report documents the end-to-end **Milestone M1 Preprocessing Pipeline** built for SIH26038. Every stage is implemented in [`preprocess_pipeline.py`](file:///home/molester/capstone/preprocess_pipeline.py) and verified on our local sample suite and high-resolution stress frames:
- **11.85× faster per-image execution** on high-resolution (`2560×2048`) retinal frames (`99.46 ms` vs. `1178.87 ms`) by resizing to `384×384` *before* Gaussian blur.
- **19.5 images/sec** batch throughput on a 4-core CPU using `ProcessPoolExecutor`.
- **100% rejection** of synthetic pitch-black (`mean < 8.0`), overexposed (`mean > 245.0`), and severely defocused (`Laplacian var < 15.0`) frames, plus **64-bit dHash** perceptual duplicate detection (`Hamming distance = 0`).
- **Pixel-exact lesion mask alignment** (`INTER_NEAREST`) synchronizing binary IDRiD-style masks with cropped/normalized RGB fundus images.

---

## 2. Target Datasets, Leakage Prevention & Cleaning Scope

### 2.1 Core & Supplementary Benchmarks

| Dataset | Role in SIH26038 | Scale / Contents | Leakage & Cleaning Protocol |
|---|---|---|---|
| **APTOS 2019** | Primary 5-fold benchmark (`QWK >= 0.935`) | 3,662 labeled `0–4` images | Remove duplicate/conflicting perceptual hashes (`dHash`); stratified 5-fold splits. |
| **EyePACS** | Self-/pre-training archive | ~88,702 images (pre-cropped unified mirror) | **Patient-grouped splits** so left/right eyes (`_left`, `_right`) never leak across folds. |
| **IDRiD** | Zero-shot Indian validation & XAI benchmark | 516 grading + 81 pixel-level masks (`MA, HE, EX, SE`) | Apply identical crop bounds `y0:y1, x0:x1` and `INTER_NEAREST` resize to masks. |
| **Messidor-2** | External cross-population zero-shot validation | 1,748 adjudicated `0–4` images | Held completely out of training; standardized with identical `384×384` pipeline. |
| **Supplementary** | Extended XAI masks, rural quality & literature tables | OIA-DDR, FGADR, e-ophtha, DIARETDB1, BRSET, DeepDRiD, Paraguay DR-FID, Mendeley 13-Class | Standardized quality audit prior to evaluation/review table synthesis. |

> **Scope Note:** Local verification benchmarks in Section 4 were executed on the 5 synthetic sample frames in `/home/molester/capstone/sample_images/` plus synthesized high-resolution (`2560×2048`) and failure-mode stress frames, as the raw multi-gigabyte Kaggle/clinical archives are not stored on this machine.

---

## 3. Pipeline Architecture & Mathematical Specification

```
Raw Fundus (H x W x 3)
  ├─► [1] Quality Gate: mean < 8.0 | mean > 245.0 | Laplacian Var < 15.0  ──► Reject / Flag
  ├─► [2] Perceptual dHash (64-bit): catch near-duplicate / conflicting grades
  ├─► [3] Vectorized Circular Crop: tight bounding box where gray > 7
  │         └─► (If Lesion Mask present) Crop mask with identical [y0:y1, x0:x1]
  ├─► [4] Fast Resize BEFORE Blur: 384 x 384 (INTER_AREA / INTER_CUBIC; INTER_NEAREST for masks)
  ├─► [5] Ben Graham Normalization: clip(4*I - 4*GaussianBlur(I, sigma=384/30) + 128, 0, 255)
  └─► [6] Circular ROI Mask Cleanup: zero pixels outside r = 0.48 * 384
```

### 3.1 Automated Frame Quality Gate (`check_fundus_quality`)
Each image is converted to 8-bit grayscale $G$ and evaluated against three rejection rules:
1. **Pitch-black / underexposed:** $\mu(G) < 8.0$
2. **Overexposed / saturated:** $\mu(G) > 245.0$
3. **Severe defocus / motion blur:** $\text{Var}(\nabla^2 G) < 15.0$

### 3.2 Perceptual Deduplication (`compute_dhash`)
To eliminate duplicate submissions and conflicting labels in APTOS 2019, grayscale images are downsampled to $9 \times 8$ and converted into a 64-bit horizontal gradient signature (`dhash_hex`). Near-identical copies yield Hamming distance $\le 4$.

### 3.3 Vectorized Circular Bounding-Box Crop (`compute_crop_bounds`)
Using boolean masking (`gray > 7`), row and column projections (`np.any(mask, axis=1/0)`) locate the exact retinal bounds $[y_0:y_1,\; x_0:x_1]$ without slow Python pixel loops.

### 3.4 Resize-Before-Blur & Ben Graham Normalization (`preprocess_fundus_fast`)
Resizing to $S \times S = 384 \times 384$ **before** smoothing reduces Gaussian convolution complexity from $\mathcal{O}(H W k_{\text{native}}^2)$ to $\mathcal{O}(S^2 k_{384}^2)$. Ben Graham color normalization then subtracts local illumination bias:
$$I_{\text{BG}}(x, y) = \operatorname{clip}\Big(4 \cdot I_{384}(x, y) - 4 \cdot \big(G_{\sigma} * I_{384}\big)(x, y) + 128,\; 0,\; 255\Big), \quad \sigma = \frac{384}{30} = 12.8$$
Finally, a centered circular mask of radius $r = 0.48 \times 384 = 184.32\text{ px}$ zeros boundary ringing artifacts.

![Four-stage preprocessing pipeline on off-center high-resolution fundus frame](report_assets/pipeline_stages_strip.png)

### 3.5 Synchronized Lesion Mask Alignment
For pixel-level XAI evaluation (IDRiD MA/HE/EX/SE masks), binary masks share the exact RGB crop box $[y_0:y_1,\; x_0:x_1]$ and are resized via `cv2.INTER_NEAREST` (preserving crisp binary `{0, 255}` boundaries) and clipped by the same $r = 0.48 \times 384$ mask.

![Raw vs aligned Ben Graham lesion mask verification](report_assets/mask_alignment_check.png)

---

## 4. Measured Verification & Benchmark Results

All metrics below were directly measured by running `/home/molester/capstone/.venv/bin/python /home/molester/capstone/preprocess_pipeline.py` (raw output saved in [`report_assets/benchmark_metrics.json`](file:///home/molester/capstone/report_assets/benchmark_metrics.json)).

### 4.1 High-Resolution Throughput Optimization (`2560 × 2048` Off-Center Frame)

| Pipeline Strategy | Execution Time | Relative Speed |
|---|---|---|
| Naive Blur-Before-Resize (`preprocess_blur_before_resize_baseline`) | `1178.87 ms` | `1.00×` |
| **Optimized Resize-Before-Blur (`preprocess_fundus_fast`)** | **`99.46 ms`** | **`11.85× faster`** |

* **Batch Parallelism (`ProcessPoolExecutor`, 4 workers):** Processed 20 images (`512×512` → `384×384`) in **`1025.66 ms`** (**`19.5 images/sec`**), compared to `460.46 ms` for 5 images sequentially.
* **High-Throughput Training I/O Strategy:** For full EyePACS (`~88,702` images) and APTOS (`3,662` images), offline pre-caching via `ProcessPoolExecutor` into **HDF5 / WebDataset** paired with `DataLoader(num_workers=..., pin_memory=True, persistent_workers=True)` eliminates repetitive CPU JPEG decoding and Gaussian blur during epochs.

### 4.2 Sample Image Audit & Ben Graham Normalization Statistics

| Sample File | Raw Size | Raw Mean / Std | Laplacian Var | ROI Mean (Post-BG) | ROI Std (Post-BG) | Status | Latency |
|---|---|---|---|---|---|---|---|
| `grade_0_normal.png` | `512×512` | `57.81 / 47.37` | `32.31` | `134.23` | `35.45` | **PASS** | `93.75 ms` *(cold)* |
| `grade_1_mild_npdr.png` | `512×512` | `57.74 / 47.30` | `33.89` | `134.28` | `35.59` | **PASS** | `26.17 ms` |
| `grade_2_moderate_npdr.png` | `512×512` | `57.60 / 47.42` | `38.64` | `134.52` | `37.52` | **PASS** | `19.63 ms` |
| `grade_3_severe_npdr.png` | `512×512` | `57.54 / 47.60` | `45.32` | `134.31` | `38.93` | **PASS** | `20.23 ms` |
| `grade_4_proliferative_dr.png` | `512×512` | `56.79 / 46.68` | `55.95` | `134.27` | `40.60` | **PASS** | `20.88 ms` |

Notice two key properties verified by the table:
1. **Illumination Invariance:** ROI mean stabilizes tightly around **`134.23–134.52`** regardless of grade.
2. **Pathology Contrast Amplification:** ROI standard deviation rises monotonically from **`35.45` (Grade 0)** to **`40.60` (Grade 4)** as retinal lesion complexity increases.

### 4.3 Quality Filter, Deduplication & Mask Alignment Checks

| Test Case | Mean Intensity | Laplacian Var | Gate Decision | Notes |
|---|---|---|---|---|
| `grade_2_moderate (Valid)` | `57.60` | `38.64` | **PASS** | Normal clinical contrast & edge sharpness |
| `pitch_black (<8 mean)` | `3.00` | `0.00` | **REJECT** | Triggered `mean < 8.0` and `Laplacian < 15.0` |
| `overexposed (>245 mean)` | `252.00` | `0.00` | **REJECT** | Triggered `mean > 245.0` and `Laplacian < 15.0` |
| `severe_defocus (<15 lap)` | `57.60` | `1.19` | **REJECT** | Triggered `Laplacian < 15.0` |

* **Perceptual dHash Verification:** Original (`70f0e0c0c4f0f070`) vs. `+2` brightness-shifted near-duplicate (`70f0e0c0c4f0f070`) yielded **Hamming distance = `0`**.
* **Mask Alignment Verification:** Synchronized crop + `INTER_NEAREST` resize preserved **`307` binary lesion pixels** aligned directly over retinal lesions inside the `r = 0.48 × 384` circle.

![Quality filter pass and rejection examples](report_assets/quality_audit_grid.png)

---

## 5. Reproducibility

To regenerate all benchmark metrics and report figures locally:

```bash
cd /home/molester/capstone
/home/molester/capstone/.venv/bin/python /home/molester/capstone/preprocess_pipeline.py
```

For printable PDF submission, open [`preprocessing_report.html`](file:///home/molester/capstone/preprocessing_report.html) in a browser and select **Print → Save as PDF**.
