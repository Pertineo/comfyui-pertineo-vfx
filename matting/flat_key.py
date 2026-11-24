# Pertineo VFX for ComfyUI
# Copyright (C) 2026 Julia Kietzmann (Pertineo, https://pertineo.de)
# SPDX-License-Identifier: GPL-3.0-or-later
# This program comes with ABSOLUTELY NO WARRANTY. It is free software, and you are welcome to
# redistribute it under the terms of the GNU GPL v3 or later; see the LICENSE and NOTICE files.

"""Pertineo VFX – Flat Background Key.

Keys a plain, (nearly) flat background, e.g. the grey studio background of generated illustrations,
stickers or emotes. Unlike segmentation models it keeps everything that is not background: detached
islands such as confetti, sparkles or neon backdrop shapes stay in the matte.

1. light median filter against noise / compression (only used for the decision, not for the output)
2. background colours are sampled at points along the image border (corners, slightly inset, edge centres);
   only grey / light samples are used, so an object touching the border is not taken as background
3. candidates = pixels whose colour distance to one of these background colours is below the tolerance
4. flood fill on the candidate mask from the border samples -> only background connected to the border is removed;
   background-coloured areas inside the subject (grey fur, a grey jacket) stay
5. soft edge in a narrow band: alpha from the colour distance, plus unpremultiply against the background colour
   (despill), so no grey fringe remains

Mode "global" skips the flood fill: a difference key over the whole image (also inside outlines), with an optional
protect mask for grey parts of the subject.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:  # only needed inside ComfyUI
    import torch
except ImportError:  # pragma: no cover - allows testing the core without torch
    torch = None

# Optional accelerators: same results, much faster on 4K frames. Pure numpy / PIL fallback otherwise.
try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None
try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None

CATEGORY = "Pertineo/Matting"


def _median(rgb, size):
    """Median filter of an HxWx3 uint8 image (decision only)."""
    size = int(size) | 1
    if cv2 is not None:
        return cv2.medianBlur(np.ascontiguousarray(rgb), size)
    return np.array(Image.fromarray(rgb).filter(ImageFilter.MedianFilter(size)))


def _near_colours(sm, cols, tolerance):
    """Mask of pixels within `tolerance` of any colour in `cols` (computed per unique image colour)."""
    h, w = sm.shape[:2]
    s = sm.astype(np.int64)
    packed = (s[..., 0] << 16) | (s[..., 1] << 8) | s[..., 2]
    uniq, inv = np.unique(packed.ravel(), return_inverse=True)
    uc = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], -1).astype(np.int32)
    cols = np.asarray(cols, np.int32)
    hit = np.zeros(len(uc), bool)
    tol2 = tolerance * tolerance
    for i in range(0, len(uc), 65536):
        d = ((uc[i:i + 65536, None, :] - cols[None, :, :]) ** 2).sum(-1)
        hit[i:i + 65536] = (d <= tol2).any(1)
    return hit[inv].reshape(h, w)


def _connected_to_seeds(cand, seeds):
    """Pixels of `cand` that are 4-connected to one of the seed points (x, y)."""
    if ndimage is not None:
        lab, _ = ndimage.label(cand)
        ids = {int(lab[y, x]) for x, y in seeds if cand[y, x]}
        if not ids:
            return np.zeros_like(cand)
        return np.isin(lab, sorted(ids))
    m = Image.fromarray((cand * 255).astype(np.uint8)).copy()  # copy: writable buffer for floodfill
    for x, y in seeds:
        if m.getpixel((x, y)) == 255:
            ImageDraw.floodfill(m, (x, y), 128)
    return np.array(m) == 128


def _despill(f, alpha, bgc, where):
    """Unpremultiply against the background colour, only for partly transparent pixels inside `where`."""
    a3 = np.clip(alpha, 1e-3, 1)[..., None]
    fixed = np.clip((f - (1 - a3) * bgc) / a3, 0, 255)
    sel = (where & (alpha > 0) & (alpha < 1))[..., None]
    return np.rint(np.where(sel, fixed, f)).astype(np.uint8)


def _dilate(mask, iterations):
    if ndimage is not None:
        return ndimage.binary_dilation(mask, np.ones((3, 3), bool), iterations=iterations)
    for _ in range(iterations):
        p = np.pad(mask, 1)
        out = np.zeros_like(mask)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                out |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
        mask = out
    return mask


def _border_samples(w, h, step=None, bottom=False):
    """Seed points along the whole border (and slightly inset), so background pockets between
    border-touching objects (e.g. a lightning bolt running off the frame) are reached too."""
    step = step or max(4, min(w, h) // 128)
    pts = []
    for inset in (0, max(1, int(min(w, h) * 0.01)), max(2, int(min(w, h) * 0.025))):
        for x in range(inset, w - inset, step):
            pts.append((x, inset))
            if bottom:
                pts.append((x, h - 1 - inset))
        ylim = h - inset if bottom else int(h * 0.95)  # sides: skip the lowest 5 %, where the subject is cut off
        for y in range(inset, ylim, step):
            pts += [(inset, y), (w - 1 - inset, y)]
    return pts


def global_key(rgb, tolerance=45.0, softness=2.0, denoise=5, despill=True, max_saturation=40, min_luma=70,
               protect=None):
    """Difference key against the flat background colour over the whole image (not only from the border):
    also removes enclosed background, e.g. inside neon outlines (heart, ring, square). protect: HxW float 0..1,
    areas that always stay opaque with their original colour (e.g. the matte of a subject with grey parts)."""
    h, w = rgb.shape[:2]
    sm = (_median(rgb, denoise) if denoise and denoise > 1 else rgb).astype(np.float32)
    cols = [sm[y, x] for x, y in _border_samples(w, h, bottom=True)
            if sm[y, x].max() - sm[y, x].min() <= max_saturation and 0.299 * sm[y, x, 0] + 0.587 * sm[y, x, 1]
            + 0.114 * sm[y, x, 2] >= min_luma]
    if not cols:
        return rgb.copy(), np.ones((h, w), np.float32)
    bgc = np.median(np.array(cols), axis=0).astype(np.float32)
    f = rgb.astype(np.float32)
    dist = np.sqrt(((sm - bgc) ** 2).sum(-1))
    lo = tolerance * 0.25
    hi = lo + tolerance * max(softness, 0.1) * 0.5
    alpha = np.clip((dist - lo) / (hi - lo), 0, 1).astype(np.float32)
    out = _despill(f, alpha, bgc, np.ones((h, w), bool)).astype(np.float32) if despill else f
    if protect is not None:
        p = np.clip(protect, 0, 1).astype(np.float32)
        out = out * (1 - p[..., None]) + f * p[..., None]
        alpha = np.maximum(alpha, p)
    return np.rint(out).astype(np.uint8), alpha


def flat_key(rgb, tolerance=45.0, softness=2.0, denoise=5, despill=True, band=None, max_saturation=40, min_luma=70,
             seed_bottom=False):
    """rgb: HxWx3 uint8. Returns (rgb_out uint8, alpha float32 0..1)."""
    h, w = rgb.shape[:2]
    if denoise and denoise > 1:
        sm = _median(rgb, denoise).astype(np.int32)
    else:
        sm = rgb.astype(np.int32)
    seeds = _border_samples(w, h, bottom=seed_bottom)
    cols = []
    for x, y in seeds:
        c = sm[y, x]
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        if c.max() - c.min() <= max_saturation and lum >= min_luma:
            cols.append(c)
    if not cols:  # nothing that looks like a flat background at the border
        return rgb.copy(), np.ones((h, w), np.float32)
    ref = np.median(np.array(cols), axis=0)
    if not seed_bottom:
        # bottom edge: only points that match the measured background almost exactly (pockets between
        # border-touching objects), never grey fur or clothing that is cut off by the frame
        step = max(4, min(w, h) // 128)
        for x in range(0, w, step):
            for y in (h - 1, h - 1 - max(1, h // 100)):
                if np.sqrt(((sm[y, x] - ref) ** 2).sum()) <= 12:
                    seeds.append((x, y))
                    cols.append(sm[y, x])
    cols = np.unique(np.array(cols), axis=0)
    cand = _near_colours(sm, cols, tolerance)
    bg = _connected_to_seeds(cand, seeds)

    if band is None:
        band = max(2, round(2 * max(w, h) / 1024))
    bgc = cols.mean(0).astype(np.float32)
    near = _dilate(bg, band) & ~bg
    f = rgb.astype(np.float32)
    dist = np.sqrt(((f - bgc) ** 2).sum(-1))
    soft = np.clip((dist - tolerance * 0.5) / (tolerance * max(softness, 0.1)), 0, 1)
    alpha = np.where(bg, 0.0, 1.0).astype(np.float32)
    alpha = np.where(near, soft, alpha).astype(np.float32)
    out = rgb.copy()
    if despill:
        out = _despill(f, alpha, bgc, near)
    return out, alpha


class PertineoFlatBackgroundKey:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("rgba", "matte", "rgb_despilled")
    FUNCTION = "run"
    DESCRIPTION = ("Keys a plain, flat background (e.g. the grey background of generated illustrations, stickers "
                   "or emotes). Keeps detached islands such as confetti, sparkles or neon backdrop shapes, removes "
                   "only background that is connected to the image border, with a soft edge and despill.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Image or frame batch on a plain, flat background (RGB, sRGB)."}),
                "tolerance": ("FLOAT", {"default": 45.0, "min": 1.0, "max": 200.0, "step": 1.0,
                    "tooltip": "Colour distance to the background (0-255 RGB units) that still counts as background. "
                               "Too low: a grey fringe or glow halo remains. Too high: grey areas of the subject "
                               "that touch the background through a gap in the outline are eaten. 30-45 for flat "
                               "grey, higher for soft glows."}),
                "softness": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 6.0, "step": 0.1,
                    "tooltip": "Width of the soft alpha ramp in the edge band, as a multiple of the tolerance. "
                               "Higher = softer, more transparent edges."}),
                "denoise": ("INT", {"default": 5, "min": 0, "max": 9, "step": 1,
                    "tooltip": "Median filter size used only for the background decision (not for the output). "
                               "Helps with noisy video frames or compression. 0 = off."}),
                "despill": ("BOOLEAN", {"default": True,
                    "tooltip": "Unpremultiply the edge pixels against the background colour, so no grey fringe "
                               "remains on dark or light backgrounds."}),
            },
            "optional": {
                "edge_band": ("INT", {"advanced": True, "default": 0, "min": 0, "max": 32, "step": 1,
                    "tooltip": "Width of the soft edge band in px. 0 = automatic (2 px per 1024 px image size)."}),
                "mode": (["border", "global"], {"default": "border",
                    "tooltip": "border: removes only background connected to the image border (keeps grey areas inside "
                               "the subject). global: difference key over the whole image, also removes background "
                               "enclosed by outlines (inside a neon heart or ring) - use protect_mask to keep grey "
                               "parts of a subject."}),
                "protect_mask": ("MASK", {"tooltip": "global mode only: areas that always stay opaque with their "
                                                     "original colour (1 = protect), e.g. the matte of the subject."}),
                "seed_bottom": ("BOOLEAN", {"advanced": True, "default": False,
                    "tooltip": "Also sample background along the bottom edge (and the lowest 5 % of the sides). Off by "
                               "default: busts and half figures are cut off at the bottom, and grey fur or clothing "
                               "touching the border would otherwise be taken as background."}),
            },
        }

    def run(self, image, tolerance, softness, denoise, despill, edge_band=0, seed_bottom=False, mode="border",
            protect_mask=None):
        rgba, mattes, rgbs = [], [], []
        for i, frame in enumerate(image):
            rgb = (frame[..., :3].cpu().numpy().clip(0, 1) * 255.0 + 0.5).astype(np.uint8)
            if mode == "global":
                prot = None
                if protect_mask is not None:
                    prot = protect_mask[i % protect_mask.shape[0]].cpu().numpy().astype(np.float32)
                    if prot.shape != rgb.shape[:2]:
                        prot = np.array(Image.fromarray(prot).resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
                out, alpha = global_key(rgb, tolerance, softness, denoise, despill, protect=prot)
            else:
                out, alpha = flat_key(rgb, tolerance, softness, denoise, despill, band=edge_band or None,
                                      seed_bottom=seed_bottom)
            o = torch.from_numpy(out.astype(np.float32) / 255.0)
            a = torch.from_numpy(alpha)
            rgbs.append(o)
            mattes.append(a)
            rgba.append(torch.cat([o, a[..., None]], dim=-1))
        return (torch.stack(rgba), torch.stack(mattes), torch.stack(rgbs))


NODE_CLASS_MAPPINGS = {"PertineoFlatBackgroundKey": PertineoFlatBackgroundKey}
NODE_DISPLAY_NAME_MAPPINGS = {"PertineoFlatBackgroundKey": "Pertineo Flat Background Key"}
