"""
SIH26038 — Member 1 (Data Engineering & Augmentation Lead)
High-Throughput Fundus Cleaning, Ben Graham Preprocessing, Mask Alignment & Benchmarking (`preprocess_pipeline.py`).

Implements:
1. Automated frame quality filtering (unreadable, pitch-black < 8, overexposed > 245, blur < 15).
2. 64-bit perceptual difference hash (`dhash`) for APTOS 2019 duplicate/conflicting-label detection.
3. Vectorized circular bounding-box crop (`gray > 7`) with synchronized IDRiD binary lesion mask alignment.
4. High-throughput `384x384` resize BEFORE Gaussian blur (`sigma = size / 30`) + Ben Graham color normalization
   + `0.48 * size` circular boundary mask.
5. `ProcessPoolExecutor` batch preprocessing & benchmark runner generating visual evidence in `report_assets/`.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class FrameAudit:
    filename: str
    raw_width: int
    raw_height: int
    mean_intensity: float
    std_intensity: float
    laplacian_var: float
    dhash_hex: str
    accepted: bool
    rejection_reasons: List[str]
    ben_graham_roi_mean: float
    ben_graham_roi_std: float
    process_ms: float


def compute_dhash(rgb_img: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) to catch duplicate/conflicting frames."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def check_fundus_quality(rgb_img: np.ndarray) -> Dict[str, Any]:
    """Evaluate brightness, contrast, and Laplacian sharpness to reject unusable clinical frames."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    mean_intensity = float(gray.mean())
    std_intensity = float(gray.std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    reasons: List[str] = []
    if mean_intensity < 8.0:
        reasons.append(f"Pitch-black / underexposed (mean {mean_intensity:.2f} < 8.0)")
    elif mean_intensity > 245.0:
        reasons.append(f"Overexposed / saturated (mean {mean_intensity:.2f} > 245.0)")
    if lap_var < 15.0:
        reasons.append(f"Severe defocus / motion blur (Laplacian var {lap_var:.2f} < 15.0)")

    return {
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "laplacian_var": lap_var,
        "accepted": len(reasons) == 0,
        "reasons": reasons,
    }


def compute_crop_bounds(rgb_img: np.ndarray, tol: int = 7) -> Tuple[int, int, int, int]:
    """Vectorized bounding-box coordinates around retinal pixels (`gray > tol`)."""
    h, w = rgb_img.shape[:2]
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return 0, h, 0, w

    r_idx = np.where(np.any(mask, axis=1))[0]
    c_idx = np.where(np.any(mask, axis=0))[0]
    if r_idx.size == 0 or c_idx.size == 0:
        return 0, h, 0, w

    y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
    x0, x1 = int(c_idx[0]), int(c_idx[-1]) + 1
    if (y1 - y0) < 16 or (x1 - x0) < 16:
        return 0, h, 0, w
    return y0, y1, x0, x1


def build_circular_mask(img_size: int, radius_ratio: float = 0.48) -> np.ndarray:
    """Boolean circular ROI mask centered at `(img_size - 1) / 2` with radius `radius_ratio * img_size`."""
    center = (img_size - 1) / 2.0
    radius = radius_ratio * img_size
    yy, xx = np.ogrid[:img_size, :img_size]
    return ((xx - center) ** 2 + (yy - center) ** 2) <= (radius ** 2)


def preprocess_fundus_fast(
    rgb_img: np.ndarray,
    img_size: int = 384,
    lesion_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Execute the full Member 1 preprocessing pipeline on an RGB array and optional binary lesion mask:
    1. Quality check + dHash calculation.
    2. Vectorized circular bounding-box crop (`gray > 7`) applied identically to RGB and `lesion_mask`.
    3. Resize to `(img_size, img_size)` BEFORE Gaussian blur (`INTER_AREA` / `INTER_CUBIC` for RGB;
       `INTER_NEAREST` for binary lesion masks).
    4. Ben Graham color normalization (`4*I - 4*GaussianBlur(I, sigma=img_size/30) + 128`).
    5. Circular mask cleanup (`0.48 * img_size`).
    """
    t0 = time.perf_counter()
    quality = check_fundus_quality(rgb_img)
    dhash_hex = compute_dhash(rgb_img)

    y0, y1, x0, x1 = compute_crop_bounds(rgb_img, tol=7)
    cropped = rgb_img[y0:y1, x0:x1]
    interp = (
        cv2.INTER_AREA
        if cropped.shape[0] > img_size or cropped.shape[1] > img_size
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(cropped, (img_size, img_size), interpolation=interp)

    sigma = img_size / 30.0
    resized_f = resized.astype(np.float32)
    blurred = cv2.GaussianBlur(resized_f, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    ben_graham = np.clip(4.0 * resized_f - 4.0 * blurred + 128.0, 0.0, 255.0).astype(np.uint8)

    circle_mask = build_circular_mask(img_size, radius_ratio=0.48)
    ben_graham[~circle_mask] = 0

    aligned_mask: Optional[np.ndarray] = None
    if lesion_mask is not None:
        m_crop = lesion_mask[y0:y1, x0:x1]
        aligned_mask = cv2.resize(m_crop, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        aligned_mask[~circle_mask] = 0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    roi_vals = ben_graham[circle_mask]

    return {
        "quality": quality,
        "dhash_hex": dhash_hex,
        "crop_bounds": (y0, y1, x0, x1),
        "cropped": cropped,
        "resized": resized,
        "ben_graham": ben_graham,
        "aligned_mask": aligned_mask,
        "roi_mean": float(roi_vals.mean()),
        "roi_std": float(roi_vals.std()),
        "process_ms": elapsed_ms,
    }


def _worker_process_path(args: Tuple[str, int]) -> FrameAudit:
    path, img_size = args
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    res = preprocess_fundus_fast(rgb, img_size=img_size)
    q = res["quality"]
    return FrameAudit(
        filename=os.path.basename(path),
        raw_width=int(rgb.shape[1]),
        raw_height=int(rgb.shape[0]),
        mean_intensity=round(q["mean_intensity"], 2),
        std_intensity=round(q["std_intensity"], 2),
        laplacian_var=round(q["laplacian_var"], 2),
        dhash_hex=res["dhash_hex"],
        accepted=bool(q["accepted"]),
        rejection_reasons=list(q["reasons"]),
        ben_graham_roi_mean=round(res["roi_mean"], 2),
        ben_graham_roi_std=round(res["roi_std"], 2),
        process_ms=round(res["process_ms"], 2),
    )


def preprocess_blur_before_resize_baseline(rgb_img: np.ndarray, img_size: int = 384) -> np.ndarray:
    """Unoptimized baseline: applies Gaussian blur at native resolution BEFORE resizing."""
    y0, y1, x0, x1 = compute_crop_bounds(rgb_img, tol=7)
    cropped = rgb_img[y0:y1, x0:x1]
    sigma = max(cropped.shape[0], cropped.shape[1]) / 30.0
    cropped_f = cropped.astype(np.float32)
    blurred = cv2.GaussianBlur(cropped_f, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = np.clip(4.0 * cropped_f - 4.0 * blurred + 128.0, 0.0, 255.0).astype(np.uint8)
    resized = cv2.resize(bg, (img_size, img_size), interpolation=cv2.INTER_AREA)
    resized[~build_circular_mask(img_size, 0.48)] = 0
    return resized


def _make_padded_highres_fundus_and_mask(size: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize an off-center high-res fundus image with black borders and matching lesion mask."""
    canvas = np.zeros((size, int(size * 1.25), 3), dtype=np.uint8)
    mask = np.zeros((size, int(size * 1.25)), dtype=np.uint8)

    cx, cy = int(size * 0.66), int(size * 0.50)
    r = int(size * 0.41)
    yy, xx = np.ogrid[: canvas.shape[0], : canvas.shape[1]]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    illum = np.clip(1.0 - 0.42 * ((dist / r) ** 2) + 0.12 * ((xx - cx) / r), 0.35, 1.0)
    canvas[inside, 0] = np.clip(195 * illum[inside], 0, 255).astype(np.uint8)
    canvas[inside, 1] = np.clip(88 * illum[inside], 0, 255).astype(np.uint8)
    canvas[inside, 2] = np.clip(44 * illum[inside], 0, 255).astype(np.uint8)

    od_x, od_y = cx - int(r * 0.42), cy - int(r * 0.04)
    cv2.circle(canvas, (od_x, od_y), int(r * 0.16), (246, 212, 148), -1)
    cv2.circle(canvas, (cx + int(r * 0.25), cy), int(r * 0.13), (125, 48, 30), -1)

    # Vessels + exudate/hemorrhage regions tracked in binary mask
    cv2.line(canvas, (od_x, od_y), (cx + int(r * 0.65), cy - int(r * 0.45)), (110, 26, 20), 10)
    cv2.line(canvas, (od_x, od_y), (cx + int(r * 0.62), cy + int(r * 0.45)), (110, 26, 20), 10)

    lesions = [
        (cx + int(r * 0.28), cy - int(r * 0.22), 28, (82, 10, 14)),
        (cx + int(r * 0.42), cy + int(r * 0.18), 22, (248, 224, 118)),
        (cx - int(r * 0.10), cy + int(r * 0.36), 24, (82, 10, 14)),
    ]
    for lx, ly, lr, col in lesions:
        cv2.circle(canvas, (lx, ly), lr, col, -1)
        cv2.circle(mask, (lx, ly), lr, 255, -1)

    return canvas, mask


def _annotate_panel(img: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """Add a clean clinical caption bar above a 384x384 visualization tile."""
    bar_h = 46 if subtitle else 30
    out = np.full((img.shape[0] + bar_h, img.shape[1], 3), 245, dtype=np.uint8)
    out[bar_h:, :, :] = img
    cv2.rectangle(out, (0, 0), (img.shape[1], bar_h), (15, 118, 110), -1)
    cv2.putText(out, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (204, 251, 241), 1, cv2.LINE_AA)
    return out


def run_benchmark_and_assets(
    sample_dir: str = "/home/molester/capstone/sample_images",
    assets_dir: str = "/home/molester/capstone/report_assets",
) -> Dict[str, Any]:
    """Run all verifiable preprocessing, quality, alignment, and speed benchmarks."""
    os.makedirs(assets_dir, exist_ok=True)
    img_size = 384

    # 1. Audit sample_images/ sequentially vs. ProcessPoolExecutor
    sample_paths = sorted(
        os.path.join(sample_dir, f)
        for f in os.listdir(sample_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    t0 = time.perf_counter()
    seq_audits = [_worker_process_path((p, img_size)) for p in sample_paths]
    seq_total_ms = (time.perf_counter() - t0) * 1000.0

    # Benchmark ProcessPoolExecutor over 20 repeated jobs (simulating batch cache pass)
    batch_jobs = [(p, img_size) for p in sample_paths] * 4
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        _ = list(ex.map(_worker_process_path, batch_jobs))
    pool_total_ms = (time.perf_counter() - t1) * 1000.0

    # 2. High-res (2048x2560) Resize-Before-Blur vs Blur-Before-Resize benchmark + Stage Strip
    hi_rgb, hi_mask = _make_padded_highres_fundus_and_mask(size=2048)

    t_fast = time.perf_counter()
    hi_res = preprocess_fundus_fast(hi_rgb, img_size=img_size, lesion_mask=hi_mask)
    fast_hi_ms = (time.perf_counter() - t_fast) * 1000.0

    t_slow = time.perf_counter()
    _ = preprocess_blur_before_resize_baseline(hi_rgb, img_size=img_size)
    slow_hi_ms = (time.perf_counter() - t_slow) * 1000.0

    speedup = slow_hi_ms / max(fast_hi_ms, 1e-6)

    # Save visual 4-stage pipeline strip
    tile_raw = cv2.resize(hi_rgb, (384, 384), interpolation=cv2.INTER_AREA)
    tile_crop = cv2.resize(hi_res["cropped"], (384, 384), interpolation=cv2.INTER_AREA)
    tile_resized = hi_res["resized"]
    tile_bg = hi_res["ben_graham"]

    strip = np.hstack([
        _annotate_panel(tile_raw, "1. Raw Padded Frame", f"{hi_rgb.shape[1]}x{hi_rgb.shape[0]} off-center"),
        _annotate_panel(tile_crop, "2. Circular Crop (gray>7)", f"Crop: {hi_res['cropped'].shape[1]}x{hi_res['cropped'].shape[0]}"),
        _annotate_panel(tile_resized, "3. Resize (384x384)", f"Before blur ({fast_hi_ms:.1f} ms total)"),
        _annotate_panel(tile_bg, "4. Ben Graham + ROI Mask", "sigma=12.8, r=0.48*384"),
    ])
    Image.fromarray(strip).save(os.path.join(assets_dir, "pipeline_stages_strip.png"))

    # 3. Mask alignment visual verification
    aligned_mask = hi_res["aligned_mask"]
    mask_rgb = np.stack([aligned_mask, np.zeros_like(aligned_mask), np.zeros_like(aligned_mask)], axis=-1)
    overlay = cv2.addWeighted(tile_bg, 0.80, mask_rgb, 0.65, 0)

    raw_mask_vis = cv2.resize(
        np.stack([hi_mask, np.zeros_like(hi_mask), np.zeros_like(hi_mask)], axis=-1),
        (384, 384),
        interpolation=cv2.INTER_NEAREST,
    )
    raw_with_mask = cv2.addWeighted(tile_raw, 0.80, raw_mask_vis, 0.65, 0)
    mask_strip = np.hstack([
        _annotate_panel(raw_with_mask, "Raw Fundus + Mask", "Unaligned native coords"),
        _annotate_panel(overlay, "Aligned Ben Graham + Mask", "Identical crop + INTER_NEAREST"),
    ])
    Image.fromarray(mask_strip).save(os.path.join(assets_dir, "mask_alignment_check.png"))

    # 4. Quality rejection edge cases + dHash check
    normal_rgb = np.asarray(Image.open(sample_paths[2]).convert("RGB"), dtype=np.uint8)
    dark_rgb = np.full((384, 384, 3), 3, dtype=np.uint8)
    bright_rgb = np.full((384, 384, 3), 252, dtype=np.uint8)
    blur_rgb = cv2.GaussianBlur(normal_rgb, (31, 31), 10.0)

    edge_cases = [
        ("grade_2_moderate (Valid)", normal_rgb),
        ("pitch_black (<8 mean)", dark_rgb),
        ("overexposed (>245 mean)", bright_rgb),
        ("severe_defocus (<15 lap)", blur_rgb),
    ]
    edge_results = []
    edge_tiles = []
    for label, arr in edge_cases:
        q = check_fundus_quality(arr)
        tile = cv2.resize(arr, (300, 300), interpolation=cv2.INTER_AREA)
        status_str = "PASS" if q["accepted"] else "REJECT"
        edge_tiles.append(
            _annotate_panel(
                tile,
                f"{status_str}: {label.split(' ')[0]}",
                f"mean={q['mean_intensity']:.1f}, lap={q['laplacian_var']:.1f}",
            )
        )
        edge_results.append({"case": label, **q})

    Image.fromarray(np.hstack(edge_tiles)).save(os.path.join(assets_dir, "quality_audit_grid.png"))

    # 5. Perceptual duplicate dHash verification
    dup_img = np.clip(normal_rgb.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    h1 = compute_dhash(normal_rgb)
    h2 = compute_dhash(dup_img)
    hamming_dup = bin(int(h1, 16) ^ int(h2, 16)).count("1")

    summary = {
        "sample_audits": [asdict(a) for a in seq_audits],
        "sequential_5_images_ms": round(seq_total_ms, 2),
        "pool_20_images_ms": round(pool_total_ms, 2),
        "pool_throughput_ips": round(len(batch_jobs) / (pool_total_ms / 1000.0), 2),
        "highres_shape": [int(hi_rgb.shape[1]), int(hi_rgb.shape[0])],
        "resize_before_blur_ms": round(fast_hi_ms, 2),
        "blur_before_resize_ms": round(slow_hi_ms, 2),
        "speedup_factor": round(speedup, 2),
        "quality_edge_cases": edge_results,
        "dhash_original": h1,
        "dhash_near_duplicate": h2,
        "dhash_hamming_distance": hamming_dup,
        "mask_nonzero_pixels_aligned": int(np.count_nonzero(aligned_mask)),
    }
    with open(os.path.join(assets_dir, "benchmark_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    metrics = run_benchmark_and_assets()
    print(json.dumps(metrics, indent=2))
