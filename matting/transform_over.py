# Pertineo VFX for ComfyUI
# Copyright (C) 2026 Julia Kietzmann (Pertineo, https://pertineo.de)
# SPDX-License-Identifier: GPL-3.0-or-later
# This program comes with ABSOLUTELY NO WARRANTY. It is free software, and you are welcome to
# redistribute it under the terms of the GNU GPL v3 or later; see the LICENSE and NOTICE files.

"""Pertineo VFX – Transform & Over.

A 2D transform (translate, scale, rotate around the layer centre) followed by compositing onto a canvas, like
Transform + Merge in Nuke. For placing generated elements (backdrop shapes, props, stickers, glows) behind or in front
of a keyed subject. Alpha convention: 1 = opaque (not ComfyUI's inverted mask convention).

Blend operations work like layer modes in Photoshop / Krita (W3C compositing): the blend formula acts only where the
layer has alpha, outside it the canvas stays untouched, alpha is always layer + canvas * (1 - layer). "under" puts the
layer behind the canvas.

Optional placement by mask: the bounding box of the layer's visible content (alpha > 0) is fitted into the bounding box
of target_mask (drawn on the canvas, e.g. in the mask editor); translate / scale / rotate then act on top of it.
"""

import math

import numpy as np
from PIL import Image

try:  # only needed inside ComfyUI
    import torch
except ImportError:  # pragma: no cover
    torch = None

CATEGORY = "Pertineo/Matting"

OPERATIONS = ["over", "under", "plus", "screen", "multiply", "max", "min", "difference"]
TARGET_FITS = ["fit inside", "fill", "keep size"]

_BLEND = {
    "over": lambda cb, cs: cs,
    "plus": lambda cb, cs: np.minimum(cb + cs, 1.0),
    "screen": lambda cb, cs: cb + cs - cb * cs,
    "multiply": lambda cb, cs: cb * cs,
    "max": np.maximum,
    "min": np.minimum,
    "difference": lambda cb, cs: np.abs(cb - cs),
}


def _resample(ch, scale, angle, tx, ty, canvas_wh, centre=None):
    """ch: list of HxW float32 planes (premultiplied). centre: (x, y) on the canvas for the layer centre
    (default: canvas centre). Returns planes on the canvas."""
    h, w = ch[0].shape
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    planes = [Image.fromarray(np.ascontiguousarray(c, np.float32)) for c in ch]
    if (nw, nh) != (w, h):
        planes = [p.resize((nw, nh), Image.LANCZOS) for p in planes]
    cw, ch_ = canvas_wh
    if centre is None:
        centre = (cw / 2, ch_ / 2)
    # output pixel -> layer pixel (inverse mapping), rotation counter-clockwise on screen (y down).
    # PIL works in continuous coordinates (pixel i covers [i, i+1]), so the centres are w / 2, not (w - 1) / 2.
    # The layer is placed on whole pixels (offset floored), so translate without rotation never softens it.
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    cx_o = math.floor(centre[0] - nw / 2) + int(tx) + nw / 2
    cy_o = math.floor(centre[1] - nh / 2) + int(ty) + nh / 2
    cx_l, cy_l = nw / 2, nh / 2
    # p_l = R(+a) (p_o - c_o) + c_l   with R(+a) = [[ca, -sa], [sa, ca]]  (inverse of the visual CCW rotation)
    coeffs = (ca, -sa, cx_l - ca * cx_o + sa * cy_o,
              sa, ca, cy_l - sa * cx_o - ca * cy_o)
    return [np.array(p.transform((cw, ch_), Image.AFFINE, coeffs, resample=Image.BICUBIC, fillcolor=0.0), np.float32)
            for p in planes]


def _bbox(mask, threshold):
    """(x0, y0, x1, y1) of mask > threshold (x1 / y1 exclusive), or None if empty."""
    ys = np.flatnonzero((mask > threshold).any(1))
    xs = np.flatnonzero((mask > threshold).any(0))
    if not len(ys) or not len(xs):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def transform_over(layer_rgb, layer_a, canvas_rgb=None, canvas_a=None, canvas_wh=None,
                   tx=0.0, ty=0.0, scale=1.0, angle=0.0, opacity=1.0, operation="over",
                   target=None, target_fit="fit inside"):
    """All arrays float32 0..1, unpremultiplied colour. target: HxW mask on the canvas (1 = place here).
    Returns (rgb_unpremult, alpha) on the canvas."""
    if canvas_rgb is not None:
        canvas_wh = (canvas_rgb.shape[1], canvas_rgb.shape[0])
        if canvas_a is None:
            canvas_a = np.ones(canvas_rgb.shape[:2], np.float32)
    else:
        if canvas_wh is None:
            canvas_wh = ((target.shape[1], target.shape[0]) if target is not None
                         else (layer_rgb.shape[1], layer_rgb.shape[0]))
        canvas_rgb = np.zeros((canvas_wh[1], canvas_wh[0], 3), np.float32)
        canvas_a = np.zeros((canvas_wh[1], canvas_wh[0]), np.float32)
    la = np.clip(layer_a, 0, 1).astype(np.float32)
    centre = None
    if target is not None:
        tb, lb = _bbox(target, 0.5), _bbox(la, 0.0)
        if tb is None:
            print("[Pertineo VFX] Transform & Over: target_mask is empty – placed at the canvas centre.")
        elif lb is None:
            print("[Pertineo VFX] Transform & Over: layer is fully transparent – nothing to place.")
        else:
            x0, y0, x1, y1 = lb  # crop the layer to its visible content, fit that box into the target box
            layer_rgb, la = layer_rgb[y0:y1, x0:x1], la[y0:y1, x0:x1]
            tw, th, cw_, chh = tb[2] - tb[0], tb[3] - tb[1], x1 - x0, y1 - y0
            fit = {"fit inside": min(tw / cw_, th / chh), "fill": max(tw / cw_, th / chh)}.get(target_fit, 1.0)
            scale = scale * fit
            centre = ((tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2)
    la = la * opacity
    planes = [layer_rgb[..., i] * la for i in range(3)] + [la]
    r, g, b, a = _resample(planes, scale, angle, tx, ty, canvas_wh, centre)
    a = np.clip(a, 0, 1)
    a3 = a[..., None]
    lp = np.clip(np.dstack([r, g, b]), 0, a3)  # premultiplied colour can never exceed alpha
    ba = canvas_a[..., None]
    cp = canvas_rgb * ba
    if operation == "under":
        out_p = cp + lp * (1 - ba)
    elif operation == "over" or operation not in _BLEND:
        out_p = lp + cp * (1 - a3)
    else:
        blend = _BLEND[operation]
        cs = np.where(a3 > 1e-6, lp / np.maximum(a3, 1e-6), 0)  # layer colour, unpremultiplied
        cs_mixed = (1 - ba) * cs + ba * blend(canvas_rgb, cs)   # W3C: blend only where the canvas exists
        out_p = a3 * cs_mixed + cp * (1 - a3)
    out_a = a + canvas_a * (1 - a)
    out = np.where(out_a[..., None] > 1e-5, out_p / np.maximum(out_a[..., None], 1e-5), 0)
    return np.clip(out, 0, 1).astype(np.float32), out_a.astype(np.float32)


class PertineoTransformOver:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "rgb", "alpha")
    FUNCTION = "run"
    DESCRIPTION = ("Transform (translate, scale, rotate around the layer centre) + composite onto a canvas, like "
                   "Transform + Merge in Nuke, with layer modes as in Photoshop / Krita (over, under, plus, screen, "
                   "multiply, max, min, difference). Without a canvas the layer is placed on a transparent canvas. "
                   "Layer alpha comes from a 4-channel image or from layer_alpha (1 = opaque). Optional target_mask: "
                   "draw where the layer should go, it is fitted into the mask's bounding box.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer": ("IMAGE", {"tooltip": "Layer to place (RGBA, or RGB plus layer_alpha)."}),
                "translate_x": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1,
                    "tooltip": "Offset of the layer centre in px, positive = right. From the canvas centre, or from "
                               "the centre of target_mask."}),
                "translate_y": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1,
                    "tooltip": "Offset of the layer centre in px, positive = down. From the canvas centre, or from "
                               "the centre of target_mask."}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01,
                    "tooltip": "Scale of the layer. With target_mask: on top of the fitted size (1 = exactly fitted)."}),
                "rotate": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 0.5,
                    "tooltip": "Degrees, counter-clockwise, around the layer centre."}),
                "operation": (OPERATIONS, {"default": "over",
                    "tooltip": "Layer mode as in Photoshop / Krita: the formula acts only where the layer has alpha, "
                               "the canvas stays untouched elsewhere. over = normal; under = layer behind the canvas; "
                               "plus = linear dodge (add), for glows; screen = softer add; multiply = shadows / "
                               "darken; max = lighten; min = darken; difference = |canvas - layer|."}),
                "opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "canvas": ("IMAGE", {"tooltip": "Background (RGB = opaque, RGBA = with alpha). Empty = transparent "
                                                "canvas of the layer size (or of the target_mask size)."}),
                "layer_alpha": ("MASK", {"tooltip": "Alpha for an RGB layer (1 = opaque), e.g. the matte of the Flat "
                                                    "Background Key. Overrides the layer's 4th channel."}),
                "target_mask": ("MASK", {"tooltip": "Where to place the layer (1 = here), drawn on the canvas, e.g. in "
                                                    "the mask editor of Load Image (painted area = 1, connect its MASK "
                                                    "output directly). The visible part of the layer is "
                                                    "fitted into the bounding box of the mask; translate / scale / "
                                                    "rotate act on top."}),
                "target_fit": (TARGET_FITS, {"default": "fit inside",
                    "tooltip": "With target_mask: fit inside = whole layer inside the box; fill = layer covers the box "
                               "(may stick out); keep size = only centre the layer in the box."}),
            },
        }

    def run(self, layer, translate_x, translate_y, scale, rotate, operation, opacity, canvas=None, layer_alpha=None,
            target_mask=None, target_fit="fit inside"):
        n = max(layer.shape[0], canvas.shape[0] if canvas is not None else 1,
                layer_alpha.shape[0] if layer_alpha is not None else 1,
                target_mask.shape[0] if target_mask is not None else 1)
        rgba, rgbs, alphas = [], [], []
        for i in range(n):
            L = layer[i % layer.shape[0]].cpu().numpy().astype(np.float32)
            lrgb = L[..., :3]
            if layer_alpha is not None:
                la = layer_alpha[i % layer_alpha.shape[0]].cpu().numpy().astype(np.float32)
                if la.shape != lrgb.shape[:2]:
                    la = np.array(Image.fromarray(np.ascontiguousarray(la)).resize((lrgb.shape[1], lrgb.shape[0]),
                                                                                  Image.BILINEAR))
            elif L.shape[-1] == 4:
                la = L[..., 3]
            else:
                la = np.ones(lrgb.shape[:2], np.float32)
            crgb = ca = None
            if canvas is not None:
                C = canvas[i % canvas.shape[0]].cpu().numpy().astype(np.float32)
                crgb, ca = C[..., :3], (C[..., 3] if C.shape[-1] == 4 else None)
            tm = None
            if target_mask is not None:
                tm = target_mask[i % target_mask.shape[0]].cpu().numpy().astype(np.float32)
                if crgb is not None and tm.shape != crgb.shape[:2]:
                    tm = np.array(Image.fromarray(np.ascontiguousarray(tm)).resize((crgb.shape[1], crgb.shape[0]),
                                                                                  Image.BILINEAR))
            out, a = transform_over(lrgb, la, crgb, ca, tx=translate_x, ty=translate_y, scale=scale,
                                    angle=rotate, opacity=opacity, operation=operation, target=tm,
                                    target_fit=target_fit)
            o, at = torch.from_numpy(out), torch.from_numpy(a)
            rgba.append(torch.cat([o, at[..., None]], -1))
            rgbs.append(o * at[..., None])  # rgb premultiplied = composite over black (over opaque canvas: the plate)
            alphas.append(at)
        return (torch.stack(rgba), torch.stack(rgbs), torch.stack(alphas))


NODE_CLASS_MAPPINGS = {"PertineoTransformOver": PertineoTransformOver}
NODE_DISPLAY_NAME_MAPPINGS = {"PertineoTransformOver": "Pertineo Transform & Over"}
