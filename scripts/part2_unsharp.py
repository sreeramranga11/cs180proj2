from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import imageio.v3 as iio
import numpy as np

# Paths point back to the repo root so the script works no matter the cwd
ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "images"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "output" / "part2" / "unsharp"
MAX_DIM_COLOR = 900
SIPS_TIMEOUT = 20


@dataclass
class UnsharpConfig:
    filename: str
    label: str
    sigma: float = 1.2
    kernel_size: int = 9
    amount: float = 1.0
    max_dim: int = MAX_DIM_COLOR


@dataclass
class SharpenEvaluation:
    sharp_filename: str = "mysharp.jpg"
    blur_sigma: float = 1.4
    blur_size: int = 11
    amount: float = 3.5
    unsharp_sigma: float = 1.4
    unsharp_size: int = 11


BLURRY_IMAGES: List[UnsharpConfig] = [
    UnsharpConfig("taj_blurry.jpg", "Taj Mahal (provided)", sigma=1.2, kernel_size=11, amount=1.4),
    UnsharpConfig("blurry1.JPG", "Blurry 1", sigma=1.1, kernel_size=9, amount=1.3),
    UnsharpConfig("blurry2.jpeg", "Blurry 2", sigma=1.0, kernel_size=9, amount=1.2),
    UnsharpConfig("blurry3.png", "Blurry 3", sigma=1.5, kernel_size=13, amount=1.5),
    UnsharpConfig("blurry4.png", "Blurry 4", sigma=1.3, kernel_size=11, amount=1.4),
    UnsharpConfig("blurry5.jpg", "Blurry 5", sigma=1.1, kernel_size=9, amount=1.3),
]

EVAL_CONFIG = SharpenEvaluation()

TAJ_SWEEP_AMOUNTS = [0.6, 1.0, 1.4, 2.0]


# utils and img stuff

def debug(message: str) -> None:
    """Simple timestamped logger so long runs have some feedback."""
    timestamp = time.strftime("%H:%M:%S")
    print(f"[part2 {timestamp}] {message}")
    sys.stdout.flush()


def convert_to_tiff(source: Path, max_dim: int) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_max{max_dim}" if max_dim else ""
    target = CACHE_DIR / f"{source.stem}{suffix}.tiff"
    if target.exists():
        try:
            if target.stat().st_mtime >= source.stat().st_mtime:
                debug(f"Cache hit for {target.name}")
                return target
            debug(f"Cache stale for {target.name}; regenerating")
        except FileNotFoundError:
            pass

    command = ["sips"]
    if max_dim:
        command.extend(["-Z", str(max_dim)])
    command.extend(["-s", "format", "tiff", str(source), "--out", str(target)])
    debug(f"Running sips for {source.name} (timeout {SIPS_TIMEOUT}s)")
    start = time.perf_counter()
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=SIPS_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover
        debug(f"sips timed out while processing {source.name}")
        raise RuntimeError(f"sips timeout for {source}") from exc
    debug(f"sips completed in {time.perf_counter() - start:.3f}s")
    return target


def load_image(name: str, max_dim: int) -> np.ndarray:
    source = IMAGES_DIR / name
    if not source.exists():
        raise FileNotFoundError(f"Image not found: {source}")

    debug(f"Loading {name} (max_dim={max_dim})")
    converted = convert_to_tiff(source, max_dim=max_dim)
    start = time.perf_counter()
    image = iio.imread(converted).astype(np.float64)
    debug(
        f"Loaded {name}: shape={image.shape}, dtype={image.dtype}, elapsed={time.perf_counter() - start:.3f}s"
    )
    if image.ndim == 2:
        data = image
    else:
        if image.shape[2] == 4:
            data = image[..., :3]
        else:
            data = image
    if data.max() > 1.0:
        data = data / 255.0
    return data.astype(np.float64)


def save_png(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(image, 0.0, 1.0)
    tmp_path = path.parent / f"{path.stem}_tmp.tiff"
    debug(f"Saving {path.relative_to(ROOT)}")
    iio.imwrite(tmp_path, (clipped * 255.0).astype(np.uint8))
    command = ["sips", "-s", "format", "png", str(tmp_path), "--out", str(path)]
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=SIPS_TIMEOUT,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Build a normalized Gaussian kernel; used for both blur and unsharp."""
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel_sum = kernel.sum()
    if kernel_sum != 0:
        kernel /= kernel_sum
    return kernel.astype(np.float64)


def convolve_channel(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # Reflect padding keeps edges from going dark while matching the classic unsharp-mask setup.
    kh, kw = kernel.shape
    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left
    padded = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape)
    return np.tensordot(windows, np.flipud(np.fliplr(kernel)), axes=((2, 3), (0, 1)))


def convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # Split RGB channels because the Laplacian used later is separable.
    if image.ndim == 2:
        return convolve_channel(image, kernel)
    channels = [convolve_channel(image[..., c], kernel) for c in range(image.shape[2])]
    return np.stack(channels, axis=-1)


def unsharp_mask(
    image: np.ndarray,
    kernel: np.ndarray,
    amount: float,
    clamp_detail: bool = False,
) -> Dict[str, np.ndarray]:
    blurred = convolve(image, kernel)
    detail = image - blurred
    if clamp_detail:
        detail = np.clip(detail, -1.0, 1.0)
    sharpened = np.clip(image + amount * detail, 0.0, 1.0)

    # Combined kernel: (1 + amount) * delta - amount * kernel
    combined_kernel = np.zeros_like(kernel)
    kh, kw = kernel.shape
    combined_kernel[kh // 2, kw // 2] = 1.0 + amount
    combined_kernel -= amount * kernel
    via_kernel = np.clip(convolve(image, combined_kernel), 0.0, 1.0)

    return {
        "blurred": blurred,
        "detail": detail,
        "sharpened": sharpened,
        "combined_kernel": combined_kernel,
        "combined_result": via_kernel,
        "kernel": kernel,
    }


def detail_visual(detail: np.ndarray) -> np.ndarray:
    # Center the detail around gray so negative values show up in blue and
    # positive values in orange without clipping.
    magnitude = np.max(np.abs(detail))
    if magnitude == 0:
        return np.full_like(detail, 0.5, dtype=np.float64)
    scaled = detail / (2 * magnitude)
    return np.clip(0.5 + scaled, 0.0, 1.0)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    err = mse(a, b)
    if err == 0:
        return float("inf")
    return 20 * math.log10(1.0 / math.sqrt(err))


# processing
def process_unsharp_cases() -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for config in BLURRY_IMAGES:
        debug(f"Processing {config.filename} ({config.label})")
        image = load_image(config.filename, max_dim=config.max_dim)
        kernel = gaussian_kernel(config.kernel_size, config.sigma)
        results = unsharp_mask(image, kernel, config.amount, clamp_detail=True)

        case_dir = OUTPUT_DIR / config.filename.split(".")[0]
        save_png(image, case_dir / "original.png")
        save_png(results["blurred"], case_dir / "gaussian_blur.png")
        save_png(detail_visual(results["detail"]), case_dir / "detail_map.png")
        save_png(results["sharpened"], case_dir / "sharpened.png")
        save_png(results["combined_result"], case_dir / "sharpened_combined.png")

        case_metrics = {
            "sigma": config.sigma,
            "kernel_size": config.kernel_size,
            "amount": config.amount,
            "combined_kernel_mse": mse(results["sharpened"], results["combined_result"]),
        }
        if config.filename == "taj_blurry.jpg":
            sweep_dir = case_dir / "amount_sweep"
            sweep_dir.mkdir(parents=True, exist_ok=True)
            sweep_metrics: Dict[str, float] = {}
            for amt in TAJ_SWEEP_AMOUNTS:
                sweep_res = unsharp_mask(image, kernel, amt, clamp_detail=True)
                suffix = f"alpha_{amt:.1f}".replace(".", "p")
                save_png(detail_visual(sweep_res["detail"]), sweep_dir / f"{suffix}_detail.png")
                save_png(sweep_res["sharpened"], sweep_dir / f"{suffix}_output.png")
                sweep_metrics[f"alpha_{amt:.1f}"] = mse(
                    sweep_res["sharpened"], sweep_res["combined_result"]
                )
            case_metrics["amount_sweep"] = sweep_metrics

        metrics[config.filename] = case_metrics
    return metrics


def process_sharp_evaluation() -> Dict[str, float]:
    debug("Running sharp image evaluation")
    sharp = load_image(EVAL_CONFIG.sharp_filename, max_dim=MAX_DIM_COLOR)
    blur_kernel = gaussian_kernel(EVAL_CONFIG.blur_size, EVAL_CONFIG.blur_sigma)
    blurred = convolve(sharp, blur_kernel)

    unsharp_kernel = gaussian_kernel(EVAL_CONFIG.unsharp_size, EVAL_CONFIG.unsharp_sigma)
    result = unsharp_mask(blurred, unsharp_kernel, EVAL_CONFIG.amount, clamp_detail=False)
    re_sharp = result["sharpened"]

    eval_dir = OUTPUT_DIR / "evaluation"
    save_png(sharp, eval_dir / "original.png")
    save_png(blurred, eval_dir / "blurred.png")
    save_png(detail_visual(result["detail"]), eval_dir / "detail_from_blur.png")
    save_png(re_sharp, eval_dir / "resharpened.png")
    save_png(np.abs(re_sharp - sharp) * 4.0, eval_dir / "difference_x4.png")

    return {
        "blur_sigma": EVAL_CONFIG.blur_sigma,
        "blur_size": EVAL_CONFIG.blur_size,
        "unsharp_sigma": EVAL_CONFIG.unsharp_sigma,
        "unsharp_size": EVAL_CONFIG.unsharp_size,
        "amount": EVAL_CONFIG.amount,
        "mse_original_vs_blur": mse(sharp, blurred),
        "mse_original_vs_resharp": mse(sharp, re_sharp),
        "psnr_original_vs_blur": psnr(sharp, blurred),
        "psnr_original_vs_resharp": psnr(sharp, re_sharp),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "unsharp_cases": process_unsharp_cases(),
        "sharp_evaluation": process_sharp_evaluation(),
    }
    metrics_path = OUTPUT_DIR / "metrics_part2_1.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    debug(f"Metrics saved to {metrics_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
