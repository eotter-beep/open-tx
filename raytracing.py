"""
Minimal numpy + matplotlib ray tracer.

Usage:
    from raytracing import run_tx
    bits = run_tx()

Or:
    python -m raytracing
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Material:
    color: np.ndarray  # shape (3,), linear 0..1
    ambient: float = 0.05
    diffuse: float = 0.9
    specular: float = 0.35
    shininess: float = 64.0
    reflection: float = 0.15


@dataclass(frozen=True)
class Sphere:
    center: np.ndarray  # shape (3,)
    radius: float
    material: Material


@dataclass(frozen=True)
class Plane:
    point: np.ndarray  # shape (3,)
    normal: np.ndarray  # shape (3,)
    material: Material


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    # Reflect direction d around normal n.
    return d - 2.0 * np.sum(d * n, axis=-1, keepdims=True) * n


def _intersect_sphere(
    ray_o: np.ndarray, ray_d: np.ndarray, sphere: Sphere
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (t, normal_at_hit).
    t is shape (N,) with np.inf for no hit.
    normal_at_hit is shape (N, 3); undefined where t=inf.
    """
    oc = ray_o - sphere.center  # (N,3)
    b = np.sum(oc * ray_d, axis=-1)  # (N,)
    c = np.sum(oc * oc, axis=-1) - sphere.radius * sphere.radius
    disc = b * b - c
    hit = disc > 0.0
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t0 = -b - sqrt_disc
    t1 = -b + sqrt_disc
    t = np.where(hit, np.where(t0 > 1e-6, t0, np.where(t1 > 1e-6, t1, np.inf)), np.inf)
    hit_t = np.isfinite(t)
    p = ray_o + ray_d * np.where(hit_t, t, 0.0)[..., None]
    n = _normalize(p - sphere.center)
    n = np.where(hit_t[..., None], n, 0.0)
    return t, n


def _intersect_plane(
    ray_o: np.ndarray, ray_d: np.ndarray, plane: Plane
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (t, normal_at_hit).
    t is shape (N,) with np.inf for no hit.
    """
    n = _normalize(plane.normal)
    denom = np.sum(ray_d * n, axis=-1)  # (N,)
    valid = np.abs(denom) > 1e-8
    t = np.sum((plane.point - ray_o) * n, axis=-1) / np.where(valid, denom, 1.0)
    t = np.where((t > 1e-6) & valid, t, np.inf)
    n_out = np.broadcast_to(n, ray_o.shape)
    # Flip normal to oppose ray direction for stable shading.
    flip = np.sum(ray_d * n_out, axis=-1) > 0.0
    n_out = np.where(flip[..., None], -n_out, n_out)
    return t, n_out


def _scene_intersect(
    ray_o: np.ndarray, ray_d: np.ndarray, objects: list[Sphere | Plane]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (t_best, n_best, obj_idx).
    obj_idx is -1 where no hit.
    """
    t_list: list[np.ndarray] = []
    n_list: list[np.ndarray] = []
    for obj in objects:
        if isinstance(obj, Sphere):
            t, n = _intersect_sphere(ray_o, ray_d, obj)
        else:
            t, n = _intersect_plane(ray_o, ray_d, obj)
        t_list.append(t)
        n_list.append(n)

    t_all = np.stack(t_list, axis=0)  # (M,N)
    n_all = np.stack(n_list, axis=0)  # (M,N,3)
    idx = np.argmin(t_all, axis=0)  # (N,)
    ar = np.arange(ray_d.shape[0])
    t_best = t_all[idx, ar]
    hit = np.isfinite(t_best)
    obj_idx = np.where(hit, idx, -1).astype(np.int32)
    n_best = n_all[idx, ar]
    return t_best, n_best, obj_idx


def render(
    width: int = 640,
    height: int = 360,
    *,
    fov_degrees: float = 55.0,
    max_depth: int = 2,
    samples: int = 1,
    seed: int | None = 0,
) -> np.ndarray:
    """
    Renders an RGB image in [0,1] with a tiny scene.
    """
    rng = np.random.default_rng(seed)

    # Camera
    cam_o = np.array([0.0, 0.8, 2.6], dtype=np.float64)
    cam_target = np.array([0.0, 0.55, 0.0], dtype=np.float64)
    cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    forward = _normalize(cam_target - cam_o)
    right = _normalize(np.cross(forward, cam_up))
    up = _normalize(np.cross(right, forward))

    aspect = width / height
    fov = np.deg2rad(fov_degrees)
    half_h = np.tan(fov / 2.0)
    half_w = aspect * half_h

    # Scene
    red = Material(np.array([0.92, 0.25, 0.22]), reflection=0.25)
    green = Material(np.array([0.22, 0.92, 0.35]), reflection=0.2)
    blue = Material(np.array([0.25, 0.45, 0.95]), reflection=0.35)
    gray = Material(
        np.array([0.75, 0.75, 0.78]),
        diffuse=0.85,
        specular=0.1,
        shininess=16.0,
        reflection=0.08,
    )

    objects: list[Sphere | Plane] = [
        Sphere(np.array([-0.75, 0.55, 0.1]), 0.55, red),
        Sphere(np.array([0.7, 0.55, -0.2]), 0.55, blue),
        Sphere(np.array([0.0, 0.25, -1.2]), 0.25, green),
        Plane(np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), gray),
    ]

    light_pos = np.array([2.2, 3.8, 2.8], dtype=np.float64)
    light_color = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    background = np.array([0.02, 0.02, 0.03], dtype=np.float64)

    # Primary rays (optionally jittered AA).
    ys, xs = np.mgrid[0:height, 0:width]
    xs = (xs + 0.5) / width
    ys = (ys + 0.5) / height
    xs = (2.0 * xs - 1.0) * half_w
    ys = (1.0 - 2.0 * ys) * half_h

    img = np.zeros((height, width, 3), dtype=np.float64)
    for s in range(samples):
        if samples > 1:
            jx = (rng.random((height, width)) - 0.5) / width
            jy = (rng.random((height, width)) - 0.5) / height
            xsr = xs + (2.0 * jx) * half_w
            ysr = ys + (2.0 * jy) * half_h
        else:
            xsr, ysr = xs, ys

        dirs = _normalize(
            forward[None, None, :]
            + xsr[..., None] * right[None, None, :]
            + ysr[..., None] * up[None, None, :]
        )

        ray_o = np.broadcast_to(cam_o, (height, width, 3)).reshape(-1, 3).copy()
        ray_d = dirs.reshape(-1, 3).copy()

        # Material property tables (indexed by object id).
        obj_colors = np.stack([o.material.color for o in objects], axis=0)  # (M,3)
        amb = np.array([o.material.ambient for o in objects], dtype=np.float64)
        diff = np.array([o.material.diffuse for o in objects], dtype=np.float64)
        spec = np.array([o.material.specular for o in objects], dtype=np.float64)
        shiny = np.array([o.material.shininess for o in objects], dtype=np.float64)
        refl = np.array([o.material.reflection for o in objects], dtype=np.float64)
        is_plane = np.array([isinstance(o, Plane) for o in objects], dtype=bool)

        throughput = np.ones((ray_d.shape[0], 3), dtype=np.float64)
        out = np.zeros_like(throughput)

        for depth in range(max_depth + 1):
            t_best, n_best, obj_idx = _scene_intersect(ray_o, ray_d, objects)
            hit = obj_idx >= 0
            miss = ~hit

            if np.any(miss):
                out[miss] += throughput[miss] * background
                throughput[miss] = 0.0

            if not np.any(hit) or np.all(
                np.sum(throughput * throughput, axis=-1) < 1e-12
            ):
                break

            # Avoid propagating inf/nan for miss rays during vectorized shading.
            t_safe = np.where(hit, t_best, 0.0)
            hit_p = ray_o + ray_d * t_safe[..., None]
            hit_n = np.where(hit[..., None], n_best, 0.0)

            # Shadow rays (hard shadows), only meaningful for hit points.
            shadow_o = hit_p + 1e-4 * hit_n
            to_light = light_pos - shadow_o
            shadow_d = _normalize(to_light)
            light_dist = np.linalg.norm(to_light, axis=-1)

            shadowed = np.zeros((ray_d.shape[0],), dtype=bool)
            if np.any(hit):
                t_sh_list: list[np.ndarray] = []
                for obj in objects:
                    if isinstance(obj, Sphere):
                        t_sh, _ = _intersect_sphere(shadow_o, shadow_d, obj)
                    else:
                        t_sh, _ = _intersect_plane(shadow_o, shadow_d, obj)
                    t_sh_list.append(t_sh)
                t_sh_all = np.stack(t_sh_list, axis=0)
                t_sh_best = np.min(t_sh_all, axis=0)
                shadowed = np.isfinite(t_sh_best) & (t_sh_best < (light_dist - 1e-4))

            # Gather material properties per ray.
            idx_safe = np.clip(obj_idx, 0, len(objects) - 1)
            mat_color = obj_colors[idx_safe]
            mat_amb = amb[idx_safe]
            mat_diff = diff[idx_safe]
            mat_spec = spec[idx_safe]
            mat_shiny = shiny[idx_safe]
            mat_refl = refl[idx_safe]

            # Vectorized shading.
            l = _normalize(light_pos - hit_p)
            ndotl = np.clip(np.sum(hit_n * l, axis=-1), 0.0, 1.0)
            h = _normalize(l - ray_d)
            ndoth = np.clip(np.sum(hit_n * h, axis=-1), 0.0, 1.0)
            ambient = mat_amb[..., None] * mat_color
            diffuse_term = mat_diff[..., None] * ndotl[..., None] * mat_color
            spec_term = (
                mat_spec[..., None] * (ndoth**mat_shiny)[..., None] * light_color
            )
            lit = (diffuse_term + spec_term) * (~shadowed)[..., None]
            shaded = ambient + lit

            # Checker pattern only on planes.
            plane_mask = is_plane[idx_safe] & hit
            if np.any(plane_mask):
                u = hit_p[:, 0]
                v = hit_p[:, 2]
                check = (
                    (np.floor(u * 2.0) + np.floor(v * 2.0)).astype(np.int32) & 1
                ) == 1
                shaded[plane_mask & check] *= 0.75

            out[hit] += throughput[hit] * shaded[hit]

            if depth == max_depth:
                break

            # Prepare reflection bounce.
            keep = hit & (mat_refl > 1e-4)
            throughput[~keep] = 0.0
            throughput[keep] *= mat_refl[keep, None]
            ray_o[keep] = hit_p[keep] + 1e-4 * hit_n[keep]
            ray_d[keep] = _normalize(_reflect(ray_d[keep], hit_n[keep]))

        img += out.reshape(height, width, 3)

    img /= float(samples)
    img = np.clip(img, 0.0, 1.0)
    # Simple gamma for display.
    return img ** (1.0 / 2.2)


def _ordered_bayer_8x8() -> np.ndarray:
    b2 = np.array([[0, 2], [3, 1]], dtype=np.int32)
    b4 = np.block([[4 * b2 + 0, 4 * b2 + 2], [4 * b2 + 3, 4 * b2 + 1]])
    b8 = np.block([[4 * b4 + 0, 4 * b4 + 2], [4 * b4 + 3, 4 * b4 + 1]])
    return b8.astype(np.float64)


def _resize_bilinear(image: np.ndarray, *, out_w: int, out_h: int) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected RGB image of shape (H, W, 3)")
    in_h, in_w, _ = image.shape
    if out_w <= 0 or out_h <= 0:
        raise ValueError("out_w/out_h must be positive")

    if (in_w, in_h) == (out_w, out_h):
        return image.astype(np.float64, copy=False)

    x = np.linspace(0.0, in_w - 1.0, out_w)
    y = np.linspace(0.0, in_h - 1.0, out_h)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, in_w - 1)
    y1 = np.clip(y0 + 1, 0, in_h - 1)
    wx = (x - x0).astype(np.float64)
    wy = (y - y0).astype(np.float64)

    Ia = image[y0[:, None], x0[None, :]]
    Ib = image[y0[:, None], x1[None, :]]
    Ic = image[y1[:, None], x0[None, :]]
    Id = image[y1[:, None], x1[None, :]]

    wa = (1.0 - wy)[:, None] * (1.0 - wx)[None, :]
    wb = (1.0 - wy)[:, None] * wx[None, :]
    wc = wy[:, None] * (1.0 - wx)[None, :]
    wd = wy[:, None] * wx[None, :]

    out = (
        Ia * wa[..., None]
        + Ib * wb[..., None]
        + Ic * wc[..., None]
        + Id * wd[..., None]
    )
    return out.astype(np.float64, copy=False)


def _blur3x3(image: np.ndarray) -> np.ndarray:
    # Separable [1,2,1]/4 blur applied twice (x then y).
    img = image.astype(np.float64, copy=False)
    pad = np.pad(img, ((0, 0), (1, 1), (0, 0)), mode="edge")
    x = (pad[:, 0:-2] + 2.0 * pad[:, 1:-1] + pad[:, 2:]) * 0.25
    pad2 = np.pad(x, ((1, 1), (0, 0), (0, 0)), mode="edge")
    y = (pad2[0:-2] + 2.0 * pad2[1:-1] + pad2[2:]) * 0.25
    return y


def _ai_super_resolve(
    image: np.ndarray,
    *,
    out_w: int,
    out_h: int,
    strength: float = 0.65,
) -> np.ndarray:
    """
    "Custom AI" upscaler: resize small render -> fit screen -> enhance edges.
    (Bilinear upscale + unsharp-mask style detail boost; stays numpy-only.)
    """
    up = _resize_bilinear(image, out_w=out_w, out_h=out_h)
    blur = _blur3x3(up)
    enhanced = np.clip(up + float(strength) * (up - blur), 0.0, 1.0)
    return enhanced


def _ema_blend(prev: np.ndarray | None, new: np.ndarray, *, alpha: float) -> np.ndarray:
    a = float(alpha)
    if not (0.0 < a <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if prev is None:
        return new
    return (1.0 - a) * prev + a * new


def _fps_scale_controller(
    scale: float,
    *,
    fps_ema: float,
    target_fps: float,
    min_scale: float,
    max_scale: float,
    responsiveness: float = 0.25,
) -> float:
    """
    Simple adaptive-resolution controller: nudges scale to meet target FPS.
    """
    tgt = max(float(target_fps), 1e-3)
    ratio = max(fps_ema, 1e-3) / tgt
    # Square-root response is gentler than linear; blend for stability.
    proposed = float(scale) * (ratio**0.5)
    blended = (1.0 - responsiveness) * float(scale) + responsiveness * proposed
    return float(np.clip(blended, float(min_scale), float(max_scale)))


def _blur3x3_luma(lum: np.ndarray) -> np.ndarray:
    if lum.ndim != 2:
        raise ValueError("expected luma image of shape (H, W)")
    pad = np.pad(lum, ((0, 0), (1, 1)), mode="edge")
    x = (pad[:, 0:-2] + 2.0 * pad[:, 1:-1] + pad[:, 2:]) * 0.25
    pad2 = np.pad(x, ((1, 1), (0, 0)), mode="edge")
    y = (pad2[0:-2] + 2.0 * pad2[1:-1] + pad2[2:]) * 0.25
    return y


def _floyd_steinberg_1bpp(
    lum: np.ndarray,
    *,
    threshold: float,
    serpentine: bool = True,
) -> np.ndarray:
    """
    Returns uint8 bitmap (H,W) of {0,1} using Floyd–Steinberg error diffusion.
    """
    h, w = lum.shape
    work = lum.astype(np.float64, copy=True)
    out = np.zeros((h, w), dtype=np.uint8)
    thr = float(threshold)

    for y in range(h):
        if serpentine and (y & 1):
            xs = range(w - 1, -1, -1)
            step = -1
        else:
            xs = range(w)
            step = 1

        for x in xs:
            old = work[y, x]
            new = 1.0 if old >= thr else 0.0
            out[y, x] = 1 if new > 0.5 else 0
            err = old - new

            x1 = x + step
            if 0 <= x1 < w:
                work[y, x1] = np.clip(work[y, x1] + err * (7.0 / 16.0), 0.0, 1.0)
            if y + 1 < h:
                if 0 <= x - step < w:
                    work[y + 1, x - step] = np.clip(
                        work[y + 1, x - step] + err * (3.0 / 16.0), 0.0, 1.0
                    )
                work[y + 1, x] = np.clip(work[y + 1, x] + err * (5.0 / 16.0), 0.0, 1.0)
                if 0 <= x1 < w:
                    work[y + 1, x1] = np.clip(
                        work[y + 1, x1] + err * (1.0 / 16.0), 0.0, 1.0
                    )

    return out


def _rgb_to_1bpp_bytes(
    image: np.ndarray,
    *,
    threshold: float = 0.5,
    dither: bool = True,
    dither_mode: str = "fs",
    preblur: bool = True,
    dither_strength: float = 1.0,
) -> bytes:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected RGB image of shape (H, W, 3)")

    h, w, _ = image.shape
    w_out = int((w + 7) // 8) * 8

    img = np.clip(image.astype(np.float64), 0.0, 1.0)
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    if w_out != w:
        lum = np.pad(lum, ((0, 0), (0, w_out - w)), mode="edge")

    if preblur:
        lum = _blur3x3_luma(lum)

    if dither and dither_mode.lower() == "ordered":
        b = _ordered_bayer_8x8()
        noise = (b / 64.0) - 0.5
        lum = np.clip(
            lum
            + noise[np.arange(h)[:, None] % 8, np.arange(w_out)[None, :] % 8]
            * (1.0 / 8.0)
            * float(dither_strength),
            0.0,
            1.0,
        )
        on = lum >= float(threshold)
        packed = np.packbits(on.astype(np.uint8), axis=1, bitorder="big")
    elif dither and dither_mode.lower() in {"fs", "floyd", "floyd-steinberg"}:
        on = _floyd_steinberg_1bpp(lum, threshold=float(threshold), serpentine=True)
        packed = np.packbits(on, axis=1, bitorder="big")
    else:
        on = lum >= float(threshold)
        packed = np.packbits(on.astype(np.uint8), axis=1, bitorder="big")
    return packed.tobytes()


def _bits_to_1bpp_image(bits: bytes, *, width: int, height: int) -> np.ndarray:
    w_out = int((width + 7) // 8) * 8
    row_bytes = w_out // 8
    buf = np.frombuffer(bits, dtype=np.uint8)
    if buf.size != height * row_bytes:
        raise ValueError("bit buffer size does not match width/height")
    packed = buf.reshape(height, row_bytes)
    unpacked = np.unpackbits(packed, axis=1, bitorder="big")
    return unpacked[:, :width]


def run_tx(
    *,
    width: int = 640,
    height: int = 360,
    fov_degrees: float = 55.0,
    max_depth: int = 2,
    samples: int = 1,
    seed: int | None = 0,
    show: bool = True,
    show_bits: bool = True,
    save_path: str | None = None,
    render_bits: bool = True,
    bit_threshold: float = 0.5,
    bit_dither: bool = True,
    bit_dither_mode: str = "fs",
    bit_preblur: bool = True,
    bit_dither_strength: float = 1.0,
    ai_scale: float = 1.0,
    ai_strength: float = 0.0,
    auto_smooth: bool = True,
    smooth_alpha: float = 0.25,
    fps_ai: bool = False,
    target_fps: float = 30.0,
    min_scale: float = 0.25,
    max_scale: float = 1.0,
    lock_fps: bool = False,
    locked_fps: float = 60.0,
    live: bool = False,
    max_frames: int | None = None,
) -> bytes:
    """
    One-call entrypoint: raytraces with numpy, optionally previews with matplotlib,
    and returns a 1bpp packed bitmap as bytes (row-major, MSB-first per byte).
    """

    def _render_one(scale: float) -> tuple[np.ndarray, bytes]:
        rt_w = max(1, int(round(width * float(scale))))
        rt_h = max(1, int(round(height * float(scale))))

        frame = render(
            width=rt_w,
            height=rt_h,
            fov_degrees=fov_degrees,
            max_depth=max_depth,
            samples=samples,
            seed=seed,
        )

        if (rt_w, rt_h) != (width, height):
            frame = _resize_bilinear(frame, out_w=width, out_h=height)
        if ai_strength > 1e-6:
            frame = _ai_super_resolve(
                frame, out_w=width, out_h=height, strength=ai_strength
            )

        bits_local = b""
        if render_bits:
            import bitrender

            bitrender.render()
            bits_local = _rgb_to_1bpp_bytes(
                frame,
                threshold=bit_threshold,
                dither=bit_dither,
                dither_mode=bit_dither_mode,
                preblur=bit_preblur,
                dither_strength=bit_dither_strength,
            )
        return frame, bits_local

    if not live:
        img, bits = _render_one(ai_scale)

        import matplotlib.pyplot as plt

        if save_path is not None:
            plt.imsave(save_path, img)
        if show:
            if render_bits and show_bits:
                bits_img = _bits_to_1bpp_image(bits, width=width, height=height)
                fig, (ax0, ax1) = plt.subplots(
                    1, 2, figsize=(width / 120.0 * 2.0, height / 120.0), dpi=120
                )
                ax0.imshow(img, interpolation="lanczos")
                ax0.set_title("RGB")
                ax0.axis("off")
                ax1.imshow(
                    bits_img, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"
                )
                ax1.set_title("1bpp")
                ax1.axis("off")
                fig.tight_layout(pad=0)
            else:
                plt.figure(figsize=(width / 120.0, height / 120.0), dpi=120)
                plt.imshow(img, interpolation="lanczos")
                plt.axis("off")
                plt.tight_layout(pad=0)
            plt.show()
        return bits

    # Live mode: adaptive scaling ("AI FPS") + temporal smoothing.
    import threading
    import time

    import matplotlib.pyplot as plt

    if not show:
        raise ValueError("live=True requires show=True")

    scale = float(np.clip(float(ai_scale), float(min_scale), float(max_scale)))
    render_fps_ema = float(target_fps)
    img_ema: np.ndarray | None = None
    bits = b""

    if render_bits and show_bits:
        fig, (ax0, ax1) = plt.subplots(
            1, 2, figsize=(width / 120.0 * 2.0, height / 120.0), dpi=120
        )
        im0 = ax0.imshow(np.zeros((height, width, 3)), interpolation="lanczos")
        ax0.set_title("RGB")
        ax0.axis("off")
        im1 = ax1.imshow(
            np.zeros((height, width)),
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="bilinear",
        )
        ax1.set_title("1bpp")
        ax1.axis("off")
        fig.tight_layout(pad=0)
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(width / 120.0, height / 120.0), dpi=120)
        im0 = ax0.imshow(np.zeros((height, width, 3)), interpolation="lanczos")
        ax0.axis("off")
        fig.tight_layout(pad=0)
        im1 = None

    plt.ion()
    plt.show(block=False)

    state_lock = threading.Lock()
    latest_img: np.ndarray | None = None
    latest_bits: bytes = b""
    stop = threading.Event()

    def _render_loop() -> None:
        nonlocal scale, render_fps_ema, latest_img, latest_bits
        while not stop.is_set():
            t0 = time.perf_counter()
            img_local, bits_local = _render_one(scale)
            dt = max(time.perf_counter() - t0, 1e-6)
            fps = 1.0 / dt
            render_fps_ema = 0.85 * render_fps_ema + 0.15 * fps
            with state_lock:
                latest_img = img_local
                latest_bits = bits_local

            if fps_ai:
                scale = _fps_scale_controller(
                    scale,
                    fps_ema=render_fps_ema,
                    target_fps=target_fps,
                    min_scale=min_scale,
                    max_scale=max_scale,
                )

    t = threading.Thread(target=_render_loop, name="open_tx_render", daemon=True)
    t.start()

    frame_idx = 0
    period = 1.0 / max(float(locked_fps), 1e-3)
    next_tick = time.perf_counter()
    last_img: np.ndarray | None = None
    last_bits: bytes = b""

    try:
        # Wait for at least one rendered frame so we always return meaningful bits.
        start_wait = time.perf_counter()
        while last_img is None and (time.perf_counter() - start_wait) < 5.0:
            with state_lock:
                if latest_img is not None:
                    last_img = latest_img
                    last_bits = latest_bits
                    latest_img = None
                    latest_bits = b""
            if last_img is None:
                time.sleep(0.01)

        while True:
            if lock_fps:
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(min(next_tick - now, 0.01))
                    continue
                next_tick += period

            with state_lock:
                if latest_img is not None:
                    last_img = latest_img
                    last_bits = latest_bits
                    latest_img = None
                    latest_bits = b""

            if last_img is not None:
                img = last_img
                bits = last_bits

                if auto_smooth:
                    img_ema = _ema_blend(img_ema, img, alpha=smooth_alpha)
                    img_show = np.clip(img_ema, 0.0, 1.0)
                else:
                    img_show = img

                im0.set_data(img_show)
                if im1 is not None and bits:
                    bits_img = _bits_to_1bpp_image(bits, width=width, height=height)
                    im1.set_data(bits_img)

            title = (
                f"RGB (fps locked={locked_fps:.0f}, render≈{render_fps_ema:.1f}, scale={scale:.2f})"
                if lock_fps
                else f"RGB (render≈{render_fps_ema:.1f}, scale={scale:.2f})"
            )
            ax0.set_title(title)

            fig.canvas.draw_idle()
            fig.canvas.flush_events()

            frame_idx += 1
            if max_frames is not None and frame_idx >= int(max_frames):
                break
            if not plt.fignum_exists(fig.number):
                break
    finally:
        stop.set()

    plt.ioff()
    return bits


if __name__ == "__main__":
    bits = run_tx()
    print(f"rendered {len(bits)} bytes of 1bpp bitmap")
