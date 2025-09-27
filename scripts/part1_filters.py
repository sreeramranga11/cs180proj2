from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import imageio.v3 as iio
import numpy as np
from matplotlib import colors as mcolors
from numpy.lib.stride_tricks import sliding_window_view

try:  # try to grab OpenCV for the Gaussian helper. fall back later if missing
    import cv2  # type: ignore
except Exception:
    cv2 = None

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "images"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "output" / "part1"
MAX_DIM = 600
SIPS_TIMEOUT = 20


def debug(message: str) -> None:
    timestamp = time.strftime("%H:%M:%S")
    print(f"[part1 {timestamp}] {message}")
    sys.stdout.flush()


def convert_to_tiff(source: Path, max_dim: int = MAX_DIM) -> Path:
    """Convert the source image to a resized TIFF so imageio can load it."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_max{max_dim}" if max_dim else ""
    target = CACHE_DIR / f"{source.stem}{suffix}.tiff"
    if target.exists():
        try:
            src_mtime = source.stat().st_mtime
            tgt_mtime = target.stat().st_mtime
        except FileNotFoundError:
            src_mtime = tgt_mtime = -1.0
        if tgt_mtime >= src_mtime:
            debug(f"Cache hit for {target.name}")
            return target
        debug(f"Cache stale for {target.name}; regenerating")

    command = ["sips"]
    if max_dim:
        command.extend(["-Z", str(max_dim)])
    command.extend(["-s", "format", "tiff", str(source), "--out", str(target)])
    debug(f"Running sips to create {target.name} with timeout {SIPS_TIMEOUT}s")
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
        debug(f"sips timed out after {SIPS_TIMEOUT}s for {source.name}")
        raise RuntimeError(f"sips timeout for {source}") from exc
    debug(f"sips finished in {time.perf_counter() - start:.3f}s for {source.name}")
    return target


def load_grayscale(name: str, max_dim: int = MAX_DIM) -> np.ndarray:
    """Load an image from the images directory and convert it to grayscale float."""
    source = IMAGES_DIR / name
    if not source.exists():
        raise FileNotFoundError(f"Image not found: {source}")

    debug(f"Loading {name} with max_dim={max_dim}")
    converted = convert_to_tiff(source, max_dim=max_dim)
    start = time.perf_counter()
    img = iio.imread(converted).astype(np.float64)
    debug(
        f"Loaded {name}: shape={img.shape}, dtype={img.dtype}, elapsed={time.perf_counter() - start:.3f}s"
    )
    if img.ndim == 2:
        gray = img
    else:
        if img.shape[2] == 4:
            img = img[..., :3]
        if img.max() > 1.0:
            img /= 255.0
        weights = np.array([0.299, 0.587, 0.114])
        gray = np.tensordot(img, weights, axes=([-1], [0]))
    if gray.max() > 1.0:
        gray /= 255.0
    return gray.astype(np.float64)


def normalize(image: np.ndarray) -> np.ndarray:
    """Scale array values to [0, 1] for visualization."""
    min_val = image.min()
    max_val = image.max()
    if np.isclose(max_val, min_val):
        return np.zeros_like(image)
    return (image - min_val) / (max_val - min_val)


def save_png(image: np.ndarray, path: Path, normalize_output: bool = True) -> None:
    """Persist an array as a PNG via a TIFF intermediate to dodge Pillow."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    debug(f"Saving {path.relative_to(ROOT)} (normalize={normalize_output})")
    data = normalize(image) if normalize_output else image
    data_u8 = np.clip(data * 255.0, 0, 255).astype(np.uint8)
    tmp_path = path.parent / f"{path.stem}_tmp.tiff"
    start = time.perf_counter()
    iio.imwrite(tmp_path, data_u8)
    debug(f"Wrote intermediate {tmp_path.name} in {time.perf_counter() - start:.3f}s")
    command = ["sips", "-s", "format", "png", str(tmp_path), "--out", str(path)]
    debug(f"Running sips png conversion for {path.name}")
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=SIPS_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover
        debug(f"sips png conversion timed out for {path.name}")
        raise RuntimeError(f"sips timeout while saving {path}") from exc
    debug(f"Saved {path.name} in {time.perf_counter() - start:.3f}s")
    tmp_path.unlink(missing_ok=True)


def pad_image(image: np.ndarray, kernel_shape: Tuple[int, int]) -> np.ndarray:
    kh, kw = kernel_shape
    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left
    return np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")


def convolve_four_loops(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    flipped = np.flipud(np.fliplr(kernel))
    padded = pad_image(image, kernel.shape)
    h, w = image.shape
    kh, kw = flipped.shape
    output = np.zeros((h, w), dtype=np.float64)
    debug(f"convolve_four_loops start: image={image.shape}, kernel={kernel.shape}")
    start = time.perf_counter()
    for i in range(h):
        for j in range(w):
            acc = 0.0
            for m in range(kh):
                for n in range(kw):
                    acc += flipped[m, n] * padded[i + m, j + n]
            output[i, j] = acc
    debug(f"convolve_four_loops finished in {time.perf_counter() - start:.3f}s")
    return output


def convolve_two_loops(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    flipped = np.flipud(np.fliplr(kernel))
    padded = pad_image(image, kernel.shape)
    h, w = image.shape
    kh, kw = flipped.shape
    output = np.zeros((h, w), dtype=np.float64)
    debug(f"convolve_two_loops start: image={image.shape}, kernel={kernel.shape}")
    start = time.perf_counter()
    for i in range(h):
        for j in range(w):
            window = padded[i : i + kh, j : j + kw]
            output[i, j] = np.sum(window * flipped)
    debug(f"convolve_two_loops finished in {time.perf_counter() - start:.3f}s")
    return output


def convolve_vectorized(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    flipped = np.flipud(np.fliplr(kernel))
    debug(f"convolve_vectorized start: image={image.shape}, kernel={kernel.shape}")
    start = time.perf_counter()
    padded = pad_image(image, kernel.shape)
    windows = sliding_window_view(padded, kernel.shape)
    result = np.tensordot(windows, flipped, axes=((2, 3), (0, 1)))
    debug(f"convolve_vectorized finished in {time.perf_counter() - start:.3f}s")
    return result


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    # I rely on the 1D helper from OpenCV when available because it keeps the
    # kernel perfectly normalized. On systems without cv2 I build the kernel
    # directly so the script still runs.
    debug(f"Building gaussian kernel size={size}, sigma={sigma}")
    if cv2 is not None:
        g1d = cv2.getGaussianKernel(ksize=size, sigma=sigma)
        kernel = g1d @ g1d.T
    else:  # fallback for environments without OpenCV
        debug("cv2.getGaussianKernel unavailable; falling back to numpy implementation")
        ax = np.arange(size) - size // 2
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel


def finite_difference_kernels() -> Tuple[np.ndarray, np.ndarray]:
    dx = np.array([[1, 0, -1]], dtype=np.float64)
    dy = np.array([[1], [0], [-1]], dtype=np.float64)
    return dx, dy


def threshold_edges(grad: np.ndarray, quantile: float) -> Tuple[np.ndarray, float]:
    thresh = float(np.quantile(grad, quantile))
    edges = (grad >= thresh).astype(np.float64)
    return edges, thresh


def orientation_rgb(dx: np.ndarray, dy: np.ndarray, magnitude: np.ndarray | None = None) -> np.ndarray:
    # Map the gradient direction to hue so that opposing directions sit on
    # opposite sides of the color wheel. Magnitude controls saturation/value.
    if magnitude is None:
        magnitude = np.hypot(dx, dy)
    hue = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)  # map [-pi, pi] → [0, 1]
    mag_norm = normalize(magnitude)
    saturation = np.clip(mag_norm ** 0.85, 0.0, 1.0)
    value = np.clip(0.15 + 0.85 * mag_norm, 0.0, 1.0)
    hsv = np.stack([hue, saturation, value], axis=-1)
    rgb = mcolors.hsv_to_rgb(hsv)
    return rgb.astype(np.float64)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {}
    debug("Starting Part 1 processing")

    # Part 1.1: Convolutions and box filter on self portrait
    stage_start = time.perf_counter()
    me_gray = load_grayscale("me.JPG")
    debug(f"me_gray stats: min={me_gray.min():.6f}, max={me_gray.max():.6f}")
    box_kernel = np.ones((9, 9), dtype=np.float64) / 81.0

    patch = me_gray[:128, :128]
    debug(f"Running convolutions on 128x128 patch for verification")
    start = time.perf_counter()
    four = convolve_four_loops(patch, box_kernel)
    metrics["part1_1_time_four_loops"] = time.perf_counter() - start
    start = time.perf_counter()
    two = convolve_two_loops(patch, box_kernel)
    metrics["part1_1_time_two_loops"] = time.perf_counter() - start
    start = time.perf_counter()
    vec = convolve_vectorized(patch, box_kernel)
    metrics["part1_1_time_vectorized"] = time.perf_counter() - start
    metrics["part1_1_patch_max_abs_diff"] = float(np.max(np.abs(four - two)))
    metrics["part1_1_two_vs_vectorized"] = float(np.max(np.abs(two - vec)))
    debug(
        f"Patch metrics: four_vs_two={metrics['part1_1_patch_max_abs_diff']:.3e}, two_vs_vec={metrics['part1_1_two_vs_vectorized']:.3e}"
    )

    try:
        from scipy.signal import convolve2d  # type: ignore

        scipy_out = convolve2d(patch, box_kernel, mode="same", boundary="fill", fillvalue=0)
        metrics["part1_1_patch_max_abs_diff_vs_scipy"] = float(np.max(np.abs(scipy_out - two)))
        metrics["scipy_status"] = "available"
        debug(
            f"scipy comparison ok, max diff={metrics['part1_1_patch_max_abs_diff_vs_scipy']:.3e}"
        )
    except Exception as exc:  # pragma: no cover
        metrics["part1_1_patch_max_abs_diff_vs_scipy"] = None
        metrics["scipy_status"] = f"unavailable: {exc}".replace("\n", " ")
        debug(f"scipy unavailable: {metrics['scipy_status']}")

    me_box = convolve_vectorized(me_gray, box_kernel)
    dx, dy = finite_difference_kernels()
    me_dx = convolve_vectorized(me_gray, dx)
    me_dy = convolve_vectorized(me_gray, dy)

    me_dir = OUTPUT_DIR / "me"
    save_png(me_gray, me_dir / "me_grayscale.png")
    save_png(me_box, me_dir / "me_box_blur.png")
    save_png(me_dx, me_dir / "me_dx.png")
    save_png(me_dy, me_dir / "me_dy.png")
    debug(f"Completed Part 1.1 in {time.perf_counter() - stage_start:.3f}s")

    # Part 1.2: Finite difference on cameraman
    stage_start = time.perf_counter()
    cam_gray = load_grayscale("cameraman.png")
    cam_dx = convolve_vectorized(cam_gray, dx)
    cam_dy = convolve_vectorized(cam_gray, dy)
    cam_grad = np.hypot(cam_dx, cam_dy)
    cam_edges, cam_thresh = threshold_edges(cam_grad, 0.92)
    cam_orientation = orientation_rgb(cam_dx, cam_dy, cam_grad)
    metrics["part1_2_threshold"] = cam_thresh
    metrics["part1_2_edge_density"] = float(cam_edges.mean())
    debug(
        f"cameraman threshold={cam_thresh:.4f}, edge_density={metrics['part1_2_edge_density']:.4f}"
    )

    cam_dir = OUTPUT_DIR / "cameraman"
    save_png(cam_gray, cam_dir / "cameraman_grayscale.png")
    save_png(cam_dx, cam_dir / "cameraman_dx.png")
    save_png(cam_dy, cam_dir / "cameraman_dy.png")
    save_png(cam_grad, cam_dir / "cameraman_gradient.png")
    save_png(cam_edges, cam_dir / "cameraman_edges.png", normalize_output=False)
    save_png(cam_orientation, cam_dir / "cameraman_orientation.png", normalize_output=False)
    debug(f"Completed Part 1.2 in {time.perf_counter() - stage_start:.3f}s")

    # Part 1.3: Gaussian smoothing and DoG
    stage_start = time.perf_counter()
    gauss = gaussian_kernel(size=9, sigma=1.6)
    cam_blur = convolve_vectorized(cam_gray, gauss)
    cam_blur_dx = convolve_vectorized(cam_blur, dx)
    cam_blur_dy = convolve_vectorized(cam_blur, dy)
    cam_blur_grad = np.hypot(cam_blur_dx, cam_blur_dy)
    cam_blur_edges, cam_blur_thresh = threshold_edges(cam_blur_grad, 0.92)
    metrics["part1_3_threshold"] = cam_blur_thresh
    metrics["part1_3_edge_density"] = float(cam_blur_edges.mean())

    dog_x = convolve_vectorized(gauss, dx)
    dog_y = convolve_vectorized(gauss, dy)
    cam_dog_dx = convolve_vectorized(cam_gray, dog_x)
    cam_dog_dy = convolve_vectorized(cam_gray, dog_y)
    cam_dog_grad = np.hypot(cam_dog_dx, cam_dog_dy)
    cam_dog_edges, _ = threshold_edges(cam_dog_grad, 0.92)
    cam_dog_orientation = orientation_rgb(cam_dog_dx, cam_dog_dy, cam_dog_grad)

    metrics["part1_3_dog_diff_dx_max"] = float(np.max(np.abs(cam_blur_dx - cam_dog_dx)))
    metrics["part1_3_dog_diff_dy_max"] = float(np.max(np.abs(cam_blur_dy - cam_dog_dy)))
    metrics["part1_3_dog_diff_grad_mean"] = float(np.mean(np.abs(cam_blur_grad - cam_dog_grad)))
    debug(
        "DoG diffs: "
        f"dx={metrics['part1_3_dog_diff_dx_max']:.3e}, "
        f"dy={metrics['part1_3_dog_diff_dy_max']:.3e}, "
        f"grad_mean={metrics['part1_3_dog_diff_grad_mean']:.3e}"
    )

    save_png(cam_blur, cam_dir / "cameraman_gaussian_blur.png")
    save_png(cam_blur_grad, cam_dir / "cameraman_gaussian_gradient.png")
    save_png(cam_blur_edges, cam_dir / "cameraman_gaussian_edges.png", normalize_output=False)
    save_png(dog_x, cam_dir / "dog_filter_x.png")
    save_png(dog_y, cam_dir / "dog_filter_y.png")
    save_png(cam_dog_dx, cam_dir / "cameraman_dog_dx.png")
    save_png(cam_dog_dy, cam_dir / "cameraman_dog_dy.png")
    save_png(cam_dog_grad, cam_dir / "cameraman_dog_gradient.png")
    save_png(cam_dog_edges, cam_dir / "cameraman_dog_edges.png", normalize_output=False)
    save_png(cam_dog_orientation, cam_dir / "cameraman_dog_orientation.png", normalize_output=False)
    grad_diff = np.abs(cam_blur_grad - cam_dog_grad)
    save_png(grad_diff, cam_dir / "cameraman_grad_difference.png")
    debug(f"Completed Part 1.3 in {time.perf_counter() - stage_start:.3f}s")

    metrics_path = OUTPUT_DIR / "part1_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    debug(f"Metrics saved to {metrics_path.relative_to(ROOT)}")
    debug("Part 1 processing complete")


if __name__ == "__main__":
    main()
