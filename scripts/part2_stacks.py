from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np

# Each entry in PAIRS describes a blend and the script writes every intermediate needed for the websote

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
IMAGES_DIR = ROOT / "images"
OUTDIR = ROOT / "output" / "part2" / "stacks"
OUTDIR.mkdir(parents=True, exist_ok=True)

# Config
PAIRS: List[Dict[str, object]] = [
    # The classic oraple example. This one mirrors the book figure.
    {
        "mode": "step_blend",
        "name": "oraple",
        "left": "apple",
        "right": "orange",
        "levels": 6, "sigma0": 1.0, "k": 2.0,
        "mask_ratio": 0.5,
        "mask_orientation": "vertical",
        "mask_feather": 35.0,
    },

    # Dual-object seam: isolate silhouettes, line up a single seam, then blend.
    {
        "mode": "dual_object_split",
        "name": "fish_bird_dual_object_split",
        "left":  "output/part2/prepared/fish_bird/fish_bird_A_prepared.png",
        "right": "output/part2/prepared/fish_bird/fish_bird_B_prepared.png",
        "mask_left":  "output/part2/prepared/fish_bird/fish_bird_mask_irregular.png",
        "mask_right": None,

        # Pull the seam toward the bird so the fish body stays intact.
        "seam_bias_px": -150,

        "seam_extra_overlap": 6,
        "split_feather": 26,
        "final_edge_feather": 2.5,
        "levels": 7, "sigma0": 1.0, "k": 2.0,
        "bg_color": [1.0, 1.0, 1.0],
    },

    # Irregular mask dropped into the palm with a bit of sky cleanup.
    {
        "mode": "masked_insert",
        "name": "hand_goat_insert",
        "left":  "output/part2/prepared/hand_goat/hand_goat_A_prepared.png",  # hand
        "right": "output/part2/prepared/hand_goat/hand_goat_B_prepared.png",  # goat
        "mask":  "output/part2/prepared/hand_goat/hand_goat_mask_oval.png",   # soft-ish oval

        "levels": 6, "sigma0": 1.0, "k": 2.0,

        "shift_B_frac": [0.0, -0.08],

        "remove_sky_from_B": True,
        "sky_hue_lo": 0.52,
        "sky_hue_hi": 0.72,
        "sky_sat_min": 0.22,
        "sky_val_min": 0.30,

        "core_dilate_sigma": 2.5,
        "core_thresh": 0.75,
        "rim_feather_sigma": 12.0,
        "mask_sigma_boost": 1.0,
        "min_interior_alpha": 0.95,

        "save_debug_masks": True,
    },
]

# img helpers
def _read_img(p: Path) -> np.ndarray:
    arr = iio.imread(p).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.max() > 1.5:
        arr /= 255.0
    return arr

def imread_any(stem: str) -> np.ndarray:
    p = Path(stem).expanduser()
    if p.suffix:
        for cand in (p, ROOT / p):
            if cand.exists():
                return _read_img(cand)
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"):
        cand = IMAGES_DIR / f"{stem}{ext}"
        if cand.exists():
            return _read_img(cand)
    raise FileNotFoundError(f"Could not locate {stem} (or images/{stem}.*)")

def to_gray(img: np.ndarray) -> np.ndarray:
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.2989 * r + 0.5870 * g + 0.1140 * b

def save_img(directory: Path, name: str, arr: np.ndarray) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    u8 = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_path = directory / name
    iio.imwrite(out_path, u8)
    return out_path

def center_crop(A: np.ndarray, h: int, w: int) -> np.ndarray:
    y0 = (A.shape[0] - h) // 2; x0 = (A.shape[1] - w) // 2
    return A[y0:y0+h, x0:x0+w, ...]

def center_crop_match(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = min(A.shape[0], B.shape[0]); w = min(A.shape[1], B.shape[1])
    return center_crop(A, h, w), center_crop(B, h, w)

def translate_with_fill(img: np.ndarray, dy: int, dx: int, fill_mode: str = "edge") -> np.ndarray:
    h, w = img.shape[:2]
    out = np.empty_like(img)
    if fill_mode == "edge":
        top = img[0:1, :, :]; bottom = img[-1:, :, :]
        left = img[:, 0:1, :]; right = img[:, -1:, :]
        out[...] = img
    elif fill_mode == "white":
        out[...] = 1.0
    else:
        out[...] = 0.0

    y_src0 = max(0, -dy); y_src1 = min(h, h - dy)
    x_src0 = max(0, -dx); x_src1 = min(w, w - dx)
    y_dst0 = y_src0 + dy; y_dst1 = y_src1 + dy
    x_dst0 = x_src0 + dx; x_dst1 = x_src1 + dx

    if y_src1 > y_src0 and x_src1 > x_src0:
        out[y_dst0:y_dst1, x_dst0:x_dst1, :] = img[y_src0:y_src1, x_src0:x_src1, :]

    if fill_mode == "edge":
        if dy > 0: out[:dy, :, :] = top
        elif dy < 0: out[y_dst1:, :, :] = bottom
        if dx > 0: out[:, :dx, :] = left
        elif dx < 0: out[:, x_dst1:, :] = right

    return out


# Frequency-domain Gaussian
def gaussian_freq_kernel(shape: Tuple[int, int], sigma: float) -> np.ndarray:
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (fx * fx + fy * fy)).astype(np.float32)

def lpf_fft(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img.copy()
    h, w = img.shape[:2]
    G = gaussian_freq_kernel((h, w), sigma)
    if img.ndim == 2:
        F = np.fft.fft2(img); return np.real(np.fft.ifft2(F * G))
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        F = np.fft.fft2(img[..., c]); out[..., c] = np.real(np.fft.ifft2(F * G))
    return out

def build_gaussian_stack(img: np.ndarray, levels: int, sigma0: float, k: float) -> List[np.ndarray]:
    return [lpf_fft(img, sigma0 * (k ** l)) for l in range(levels)]

def build_laplacian_stack(img: np.ndarray, levels: int, sigma0: float, k: float) -> List[np.ndarray]:
    G = build_gaussian_stack(img, levels, sigma0, k)
    L = [G[l] - G[l + 1] for l in range(levels - 1)]
    L.append(G[-1])
    return L

def build_mask_stack(mask: np.ndarray, levels: int, sigma0: float, k: float, sigma_boost: float = 1.0) -> List[np.ndarray]:
    return [np.clip(lpf_fft(mask, sigma_boost * sigma0 * (k ** l)), 0.0, 1.0) for l in range(levels)]

def reconstruct_from_laplacian(L: List[np.ndarray]) -> np.ndarray:
    rec = np.zeros_like(L[0])
    for band in L:
        rec += band
    return np.clip(rec, 0.0, 1.0)

def soft_gauss(mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.clip(mask, 0.0, 1.0)
    h, w = mask.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    G = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx*fx + fy*fy)).astype(np.float32)
    F = np.fft.fft2(mask)
    return np.clip(np.real(np.fft.ifft2(F * G)), 0.0, 1.0)


# HSV & sky detection
def rgb_to_hsv_np(img: np.ndarray) -> np.ndarray:
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    maxc = np.max(img, axis=2); minc = np.min(img, axis=2)
    v = maxc
    s = (maxc - minc) / (maxc + 1e-8)
    h = np.zeros_like(v)

    mask = maxc != minc
    rc = (maxc - r) / (maxc - minc + 1e-8)
    gc = (maxc - g) / (maxc - minc + 1e-8)
    bc = (maxc - b) / (maxc - minc + 1e-8)

    cond_r = mask & (r == maxc)
    cond_g = mask & (g == maxc)
    cond_b = mask & (b == maxc)
    h[cond_r] = (bc - gc)[cond_r]
    h[cond_g] = 2.0 + (rc - bc)[cond_g]
    h[cond_b] = 4.0 + (gc - rc)[cond_b]
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)

def detect_blue_sky(img: np.ndarray,
                    in_mask: np.ndarray | None,
                    hue_lo: float, hue_hi: float,
                    sat_min: float, val_min: float) -> np.ndarray:
    hsv = rgb_to_hsv_np(img)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sky = (H >= hue_lo) & (H <= hue_hi) & (S >= sat_min) & (V >= val_min)
    if in_mask is not None:
        sky &= (in_mask > 0.05)
    sky = sky.astype(np.float32)
    sky = soft_gauss(sky, 1.0)
    sky = (sky > 0.35).astype(np.float32)
    sky = soft_gauss(sky, 2.0)
    return np.clip(sky, 0.0, 1.0)

# ORAPLE
def run_step_blend(cfg: Dict[str, object], pair_dir: Path) -> Dict[str, str]:
    A = imread_any(cfg["left"]); B = imread_any(cfg["right"])
    A, B = center_crop_match(A, B)

    h, w = A.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    if cfg.get("mask_orientation", "vertical") == "vertical":
        mask[:, : int(w * float(cfg.get("mask_ratio", 0.5)))] = 1.0
    else:
        mask[: int(h * float(cfg.get("mask_ratio", 0.5))), :] = 1.0
    mask = soft_gauss(mask, float(cfg.get("mask_feather", 35.0)))

    levels = int(cfg.get("levels", 6)); sigma0 = float(cfg.get("sigma0", 1.0)); k = float(cfg.get("k", 2.0))
    LA = build_laplacian_stack(A, levels, sigma0, k)
    LB = build_laplacian_stack(B, levels, sigma0, k)
    GM = build_mask_stack(mask, levels, sigma0, k)

    blended_bands = []
    for l in range(levels):
        m = GM[l][..., None]
        blended_bands.append(m * LA[l] + (1.0 - m) * LB[l])
    result = reconstruct_from_laplacian(blended_bands)
    save_img(pair_dir, "A_input.png", A)
    save_img(pair_dir, "B_input.png", B)
    save_img(pair_dir, "mask_input.png", np.stack([mask, mask, mask], -1))

    bands_A = stack_triplet_for_view(LA)
    bands_B = stack_triplet_for_view(LB)
    bands_blend = stack_triplet_for_view(blended_bands)
    grid_save(pair_dir, "bands_A.png", bands_A, ["Apple high", "Apple mid", "Apple low"], cols=3, figsize=(9, 4))
    grid_save(pair_dir, "bands_B.png", bands_B, ["Orange high", "Orange mid", "Orange low"], cols=3, figsize=(9, 4))
    grid_save(pair_dir, "bands_blend.png", bands_blend, ["Blend high", "Blend mid", "Blend low"], cols=3, figsize=(9, 4))
    grid_save(
        pair_dir,
        "stack_montage.png",
        [A, B, np.stack([mask, mask, mask], -1), result],
        ["Apple input", "Orange input", "Half mask", "Oraple result"],
        cols=2,
        figsize=(10, 8),
    )

    save_img(pair_dir, "blend_result.png", result)
    return {
        "blend": str(pair_dir / "blend_result.png"),
        "stack_montage": str(pair_dir / "stack_montage.png"),
    }

# FISH - BIRD (with seam bias)
def bbox_from_mask(M: np.ndarray) -> Tuple[int,int,int,int]:
    ys, xs = np.where(M > 0.5)
    if len(ys) == 0:
        return 0, M.shape[0], 0, M.shape[1]
    return ys.min(), ys.max()+1, xs.min(), xs.max()+1

def auto_mask_bird_via_bg(B: np.ndarray) -> np.ndarray:
    H, W, _ = B.shape
    s = max(2, int(0.06 * min(H, W)))
    corners = np.concatenate([
        B[:s, :s, :].reshape(-1, 3),
        B[:s, -s:, :].reshape(-1, 3),
        B[-s:, :s, :].reshape(-1, 3),
        B[-s:, -s:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(B - bg[None, None, :], axis=2)
    m = (dist > np.mean(dist)).astype(np.float32)
    return soft_gauss(m, 1.0)

def run_dual_object_split(cfg: Dict[str, object], pair_dir: Path) -> Dict[str, str]:
    A = imread_any(cfg["left"]); B = imread_any(cfg["right"])
    A, B = center_crop_match(A, B)
    if cfg.get("mask_left"):
        MA0 = np.clip(to_gray(imread_any(cfg["mask_left"])), 0.0, 1.0)
    else:
        dist = np.linalg.norm(A - 1.0, axis=2); MA0 = (dist > 0.25).astype(np.float32)
    if cfg.get("mask_right"):
        MB0 = np.clip(to_gray(imread_any(cfg["mask_right"])), 0.0, 1.0)
    else:
        MB0 = auto_mask_bird_via_bg(B)

    H, W = MA0.shape
    _, _, x0A, x1A = bbox_from_mask(MA0)
    _, _, x0B, x1B = bbox_from_mask(MB0)
    fishR, birdL = x1A, x0B

    # original seam, then apply bias and keep it inside image
    overlap = int(cfg.get("seam_extra_overlap", 6))
    seam = (fishR + birdL) // 2
    seam += int(cfg.get("seam_bias_px", 0))                 # <-- seam bias
    seam = max(overlap + 1, min(W - overlap - 2, seam))     # <-- clamp

    X = np.arange(W)[None, :].repeat(H, axis=0)
    MA = (X <= seam + overlap).astype(np.float32) * MA0
    MB = (X >  seam - overlap).astype(np.float32) * MB0
    Mhard = np.where(MA + MB > 1e-6, MA / (MA + MB + 1e-6), 0.0)
    Mblend = soft_gauss(Mhard, float(cfg.get("split_feather", 26.0)))

    levels = int(cfg.get("levels", 7)); sigma0 = float(cfg.get("sigma0", 1.0)); k = float(cfg.get("k", 2.0))
    LA = build_laplacian_stack(A, levels, sigma0, k)
    LB = build_laplacian_stack(B, levels, sigma0, k)
    GM = build_mask_stack(Mblend, levels, sigma0, k)

    blended_bands = []
    for l in range(levels):
        m = GM[l][..., None]
        blended_bands.append(m * LA[l] + (1.0 - m) * LB[l])
    inside = reconstruct_from_laplacian(blended_bands)

    U = np.clip(MA + MB, 0.0, 1.0)
    vis = soft_gauss(U * MA0, float(cfg.get("final_edge_feather", 2.5)))
    bg = np.array(cfg.get("bg_color", [1.0, 1.0, 1.0]), dtype=np.float32)[None, None, :]
    result = inside * vis[..., None] + (1.0 - vis[..., None]) * bg

    save_img(pair_dir, "A_input.png", A)
    save_img(pair_dir, "B_input.png", B)
    save_img(pair_dir, "mask_input.png", np.stack([Mblend, Mblend, Mblend], -1))
    save_img(pair_dir, "A_masked.png", A * MA[..., None])
    save_img(pair_dir, "B_masked.png", B * MB[..., None])

    bands_A = stack_triplet_for_view(LA)
    bands_B = stack_triplet_for_view(LB)
    bands_blend = stack_triplet_for_view(blended_bands)
    grid_save(pair_dir, "bands_A.png", bands_A, ["Fish high", "Fish mid", "Fish low"], cols=3, figsize=(9, 4))
    grid_save(pair_dir, "bands_B.png", bands_B, ["Bird high", "Bird mid", "Bird low"], cols=3, figsize=(9, 4))
    grid_save(pair_dir, "bands_blend.png", bands_blend, ["Blend high", "Blend mid", "Blend low"], cols=3, figsize=(9, 4))
    grid_save(
        pair_dir,
        "stack_montage.png",
        [A, B, np.stack([Mblend, Mblend, Mblend], -1), result],
        ["Fish input", "Bird input", "Blend mask", "Composite"],
        cols=2,
        figsize=(10, 8),
    )

    save_img(pair_dir, "blend_result.png", result)
    return {
        "blend": str(pair_dir / "blend_result.png"),
        "stack_montage": str(pair_dir / "stack_montage.png"),
    }

# HAND - GOAT
def rgb01(a: float, b: float, c: float) -> np.ndarray:
    return np.array([a, b, c], dtype=np.float32)[None, None, :]

def run_masked_insert(cfg: Dict[str, object], pair_dir: Path) -> Dict[str, str]:
    A = imread_any(cfg["left"])     # hand
    B = imread_any(cfg["right"])    # goat
    A, B = center_crop_match(A, B)

    dy_px = dx_px = 0
    if "shift_B_frac" in cfg:
        dyf, dxf = cfg["shift_B_frac"]
        dy_px = int(round(dyf * A.shape[0])); dx_px = int(round(dxf * A.shape[1]))
    elif "shift_B_px" in cfg:
        dy_px, dx_px = map(int, cfg["shift_B_px"])
    if dy_px or dx_px:
        B = translate_with_fill(B, dy_px, dx_px, fill_mode="edge")

    M0 = np.clip(to_gray(imread_any(cfg["mask"])), 0.0, 1.0)

    M1 = M0.copy()
    if cfg.get("remove_sky_from_B", False):
        sky = detect_blue_sky(
            B, M0,
            float(cfg.get("sky_hue_lo", 0.52)),
            float(cfg.get("sky_hue_hi", 0.72)),
            float(cfg.get("sky_sat_min", 0.22)),
            float(cfg.get("sky_val_min", 0.30)),
        )
        M1 = np.clip(M0 * (1.0 - sky), 0.0, 1.0)
        if cfg.get("save_debug_masks", False):
            save_img(pair_dir, "debug_sky_mask.png", np.stack([sky, sky, sky], -1))
            save_img(pair_dir, "debug_mask_after_sky.png", np.stack([M1, M1, M1], -1))

    core = (soft_gauss(M1, float(cfg.get("core_dilate_sigma", 2.5))) >
            float(cfg.get("core_thresh", 0.75))).astype(np.float32)
    rim  = soft_gauss(M1, float(cfg.get("rim_feather_sigma", 12.0)))
    min_alpha = float(cfg.get("min_interior_alpha", 0.95))
    M = np.clip(np.where(core > 0.5, np.maximum(rim, min_alpha), rim), 0.0, 1.0)

    if cfg.get("save_debug_masks", False):
        save_img(pair_dir, "debug_core.png", np.stack([core, core, core], -1))
        save_img(pair_dir, "debug_rim.png",  np.stack([rim, rim, rim], -1))
        save_img(pair_dir, "debug_final_mask.png", np.stack([M, M, M], -1))

    levels = int(cfg.get("levels", 6)); sigma0 = float(cfg.get("sigma0", 1.0)); k = float(cfg.get("k", 2.0))
    sigma_boost = float(cfg.get("mask_sigma_boost", 1.0))

    LA = build_laplacian_stack(A, levels, sigma0, k)
    LB = build_laplacian_stack(B, levels, sigma0, k)
    GM = build_mask_stack(M, levels, sigma0, k, sigma_boost=sigma_boost)

    blended_bands = []
    for l in range(levels):
        m = GM[l][..., None]
        blended_bands.append((1.0 - m) * LA[l] + m * LB[l])
    result = reconstruct_from_laplacian(blended_bands)

    save_img(pair_dir, "A_input.png", A)
    save_img(pair_dir, "B_input.png", B)
    save_img(pair_dir, "mask_input.png", np.stack([M, M, M], -1))
    save_img(pair_dir, "mask.png", np.stack([M, M, M], -1))

    bands_A = stack_triplet_for_view(LA)
    bands_B = stack_triplet_for_view(LB)
    bands_blend = stack_triplet_for_view(blended_bands)
    grid_save(pair_dir, "bands_A.png", bands_A, ["Hand high", "Hand mid", "Hand low"], cols=3, figsize=(9, 4))
    grid_save(pair_dir, "bands_B.png", bands_B, ["Goat high", "Goat mid", "Goat low"], cols=3, figsize=(9, 4))
    grid_save(pair_dir, "bands_blend.png", bands_blend, ["Blend high", "Blend mid", "Blend low"], cols=3, figsize=(9, 4))
    grid_save(
        pair_dir,
        "stack_montage.png",
        [A, B, np.stack([M, M, M], -1), result],
        ["Hand input", "Goat input", "Palm mask", "Composite"],
        cols=2,
        figsize=(10, 8),
    )

    save_img(pair_dir, "insert_result.png", result)
    return {
        "blend": str(pair_dir / "insert_result.png"),
        "stack_montage": str(pair_dir / "stack_montage.png"),
    }

# Plot helper
def grid_save(directory: Path, name: str, imgs: List[np.ndarray], titles: List[str], cols: int, figsize=(12, 10)) -> Path:
    rows = int(np.ceil(len(imgs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.array(axes).reshape(rows, cols)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= len(imgs):
            continue
        im = imgs[i]
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(np.clip(im, 0, 1))
        ax.set_title(titles[i], fontsize=9)
    fig.tight_layout()
    out_path = directory / name
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def stack_triplet_for_view(stack: List[np.ndarray]) -> List[np.ndarray]:
    def normalize_for_view(img: np.ndarray) -> np.ndarray:
        arr = img.astype(np.float32, copy=False)
        arr = arr - arr.min()
        maxv = arr.max()
        if maxv <= 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        return arr / maxv

    if not stack:
        return []
    if len(stack) == 1:
        view = normalize_for_view(stack[0])
        return [view, view, view]
    hi = normalize_for_view(stack[0])
    mid = normalize_for_view(stack[min(len(stack) // 2, len(stack) - 1)])
    lo = normalize_for_view(stack[-1])
    return [hi, mid, lo]

# processing
def process_pair(cfg: Dict[str, object]) -> Dict[str, str]:
    mode = cfg.get("mode", "step_blend")
    pair_dir = OUTDIR / str(cfg["name"])
    pair_dir.mkdir(parents=True, exist_ok=True)

    if mode == "step_blend":
        return run_step_blend(cfg, pair_dir)
    if mode == "dual_object_split":
        return run_dual_object_split(cfg, pair_dir)
    if mode == "masked_insert":
        return run_masked_insert(cfg, pair_dir)
    raise ValueError(f"Unknown mode: {mode}")

def main() -> Dict[str, Dict[str, str]]:
    report: Dict[str, Dict[str, str]] = {}
    for cfg in PAIRS:
        report[cfg["name"]] = process_pair(cfg)
    (OUTDIR / "stacks_report.json").write_text(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
