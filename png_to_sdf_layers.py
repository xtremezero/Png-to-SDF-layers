bl_info = {
    "name": "PNG to SDF Layers",
    "author": "Custom Add-on",
    "version": (1, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > PNG to SDF",
    "description": "Color-quantize a PNG into separated SDF layers with automatic gradient detection, adaptive subdivision, and per-vertex gradient painting.",
    "category": "Import-Export",
}

import os
from bisect import bisect_left, bisect_right
import bpy
import bmesh
import numpy as np
from mathutils import Vector, geometry


# ---------------------------------------------------------------------------
# Color & Blender version compatibility helpers
# ---------------------------------------------------------------------------

_RGB_WEIGHTS = np.array([2.0 / 9.0, 4.0 / 9.0, 3.0 / 9.0], dtype=np.float32)


def _srgb_to_linear_array(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _srgb_to_linear_rgba(rgba):
    rgb = _srgb_to_linear_array(np.asarray(rgba[:3], dtype=np.float32))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(rgba[3]))


def _rgb_to_hex(rgb) -> str:
    r = int(np.clip(round(float(rgb[0]) * 255.0), 0, 255))
    g = int(np.clip(round(float(rgb[1]) * 255.0), 0, 255))
    b = int(np.clip(round(float(rgb[2]) * 255.0), 0, 255))
    return f"{r:02x}{g:02x}{b:02x}"


def _luminance_srgb(rgb) -> float:
    return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])


def _ensure_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat.node_tree


def _set_material_transparency_mode(mat: bpy.types.Material, blended: bool):
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED" if blended else "DITHERED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND" if blended else "CLIP"
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "NONE" if blended else "CLIP"


def _write_vertex_colors_srgb(mesh: bpy.types.Mesh, loop_rgb_srgb: np.ndarray, attr_name="Col"):
    """Writes per-corner RGB sRGB values (shape: [num_loops, 3]) in bulk."""
    while mesh.color_attributes:
        mesh.color_attributes.remove(mesh.color_attributes[0])

    n_loops = len(mesh.loops)
    attr = mesh.color_attributes.new(name=attr_name, type="BYTE_COLOR", domain="CORNER")
    if n_loops == 0:
        mesh.color_attributes.active_color = attr
        mesh.color_attributes.render_color_index = 0
        return

    rgba_srgb = np.ones((n_loops, 4), dtype=np.float32)
    rgba_srgb[:, :3] = np.clip(loop_rgb_srgb, 0.0, 1.0)

    if hasattr(attr.data[0], "color_srgb"):
        attr.data.foreach_set("color_srgb", np.ascontiguousarray(rgba_srgb.ravel()))
    else:
        rgba_lin = rgba_srgb.copy()
        rgba_lin[:, :3] = _srgb_to_linear_array(rgba_srgb[:, :3])
        attr.data.foreach_set("color", np.ascontiguousarray(rgba_lin.ravel()))

    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = 0


def _write_flat_vertex_color(mesh: bpy.types.Mesh, srgb_rgb, attr_name="Col"):
    n_loops = len(mesh.loops)
    rgb = np.broadcast_to(np.asarray(srgb_rgb, dtype=np.float32)[None, :], (n_loops, 3)).copy()
    _write_vertex_colors_srgb(mesh, rgb, attr_name=attr_name)


def _sanitize_name(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in name)
    return cleaned.strip("_") or "image"


def _get_mix_rgba_sockets(mix_node: bpy.types.Node):
    rgba_in = [s for s in mix_node.inputs if s.type == "RGBA"]
    rgba_out = [s for s in mix_node.outputs if s.type == "RGBA"]
    return mix_node.inputs[0], rgba_in[0], rgba_in[1], rgba_out[0]


# ---------------------------------------------------------------------------
# Pure-NumPy image loading, resizing, quantization, gradient merging, and SDF
# ---------------------------------------------------------------------------

def _resize_rgba_premul(rgba: np.ndarray, max_size: int) -> np.ndarray:
    h, w, _ = rgba.shape
    if max_size <= 0 or max(h, w) <= max_size:
        return rgba

    scale = max_size / float(max(h, w))
    new_w = max(4, int(round(w * scale)))
    new_h = max(4, int(round(h * scale)))

    premul = np.empty_like(rgba, dtype=np.float32)
    premul[..., :3] = rgba[..., :3] * rgba[..., 3:4]
    premul[..., 3] = rgba[..., 3]

    while h >= 2 * new_h and w >= 2 * new_w:
        h2, w2 = h // 2, w // 2
        premul = premul[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2, 4).mean(axis=(1, 3))
        h, w = h2, w2

    if h != new_h or w != new_w:
        ys = np.linspace(0.0, h - 1.0, new_h, dtype=np.float32)
        xs = np.linspace(0.0, w - 1.0, new_w, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = np.minimum(x0 + 1, w - 1)
        wy = (ys - y0)[:, None, None]
        wx = (xs - x0)[None, :, None]

        top = premul[y0[:, None], x0[None, :]] * (1.0 - wx) + premul[y0[:, None], x1[None, :]] * wx
        bot = premul[y1[:, None], x0[None, :]] * (1.0 - wx) + premul[y1[:, None], x1[None, :]] * wx
        premul = top * (1.0 - wy) + bot * wy

    out = np.zeros_like(premul, dtype=np.float32)
    alpha = np.clip(premul[..., 3], 0.0, 1.0)
    nz = alpha > 1e-4
    out[nz, :3] = np.clip(premul[nz, :3] / alpha[nz, None], 0.0, 1.0)
    out[..., 3] = alpha
    return out


def _load_png_rgba(filepath: str, max_size: int) -> np.ndarray:
    abs_path = bpy.path.abspath(filepath)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image file not found: {abs_path}")

    img = bpy.data.images.load(abs_path, check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            raise ValueError("Loaded image has invalid dimensions.")
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgba = buf.reshape((h, w, 4)).copy()
    finally:
        bpy.data.images.remove(img)

    return _resize_rgba_premul(rgba, max_size)


def _compact_clusters(points: np.ndarray, labels: np.ndarray):
    uniq = np.unique(labels)
    remap = np.full(int(labels.max()) + 1, -1, dtype=np.int32)
    centroids = np.empty((len(uniq), 3), dtype=np.float32)
    counts = np.empty(len(uniq), dtype=np.int64)
    for new_id, old_id in enumerate(uniq):
        remap[old_id] = new_id
        sel = labels == old_id
        centroids[new_id] = points[sel].mean(axis=0)
        counts[new_id] = int(sel.sum())
    return centroids, remap[labels], counts


def _merge_closest_pair(labels: np.ndarray, centroids: np.ndarray, counts: np.ndarray, i: int, j: int):
    ci, cj = counts[i], counts[j]
    centroids[i] = (centroids[i] * ci + centroids[j] * cj) / float(ci + cj)
    counts[i] = ci + cj
    labels[labels == j] = i
    labels[labels > j] -= 1
    centroids = np.delete(centroids, j, axis=0)
    counts = np.delete(counts, j, axis=0)
    return labels, centroids, counts


def _kmeans_weighted(points: np.ndarray, k: int, max_iters: int = 24, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = points.shape[0]
    if n == 0:
        raise ValueError("No opaque pixels available for quantization.")

    sample = points[rng.choice(n, size=60000, replace=False)] if n > 60000 else points
    unique_u8, unique_idx = np.unique(
        np.round(sample * 255.0).astype(np.uint8), axis=0, return_index=True
    )
    if unique_u8.shape[0] <= k:
        centroids = sample[unique_idx].astype(np.float32)
    else:
        sw = np.sqrt(_RGB_WEIGHTS)
        s_w = sample * sw[None, :]
        centroids = np.empty((k, 3), dtype=np.float32)
        centroids[0] = sample[int(rng.integers(0, sample.shape[0]))]
        min_d2 = np.sum((s_w - (centroids[0] * sw)[None, :]) ** 2, axis=1)

        for i in range(1, k):
            total = float(min_d2.sum())
            if total <= 1e-12:
                centroids[i] = sample[int(rng.integers(0, sample.shape[0]))]
            else:
                centroids[i] = sample[int(rng.choice(sample.shape[0], p=min_d2 / total))]
            d2 = np.sum((s_w - (centroids[i] * sw)[None, :]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)

        for _ in range(max_iters):
            diff = sample[:, None, :] - centroids[None, :, :]
            dist2 = np.sum((diff * diff) * _RGB_WEIGHTS[None, None, :], axis=2)
            labels_s = np.argmin(dist2, axis=1)
            new_c = centroids.copy()
            moved = 0.0
            for ci in range(k):
                sel = labels_s == ci
                if np.any(sel):
                    cand = sample[sel].mean(axis=0)
                    moved = max(moved, float(np.linalg.norm(cand - centroids[ci])))
                    new_c[ci] = cand
            centroids = new_c
            if moved < 1e-4:
                break

    labels = np.empty(n, dtype=np.int32)
    chunk = 100000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        diff = points[start:end, None, :] - centroids[None, :, :]
        dist2 = np.sum((diff * diff) * _RGB_WEIGHTS[None, None, :], axis=2)
        labels[start:end] = np.argmin(dist2, axis=1)

    return _compact_clusters(points, labels)


def _merge_gradient_clusters(
    orig_rgb: np.ndarray,
    label_map: np.ndarray,
    centroids: np.ndarray,
    edge_tol: float,
):
    """
    Merges adjacent quantized clusters whose ORIGINAL unquantized pixel colors
    transition smoothly across their shared border (gradient bands) while keeping
    sharp color edges separate.
    """
    k = centroids.shape[0]
    if k <= 1:
        opaque = label_map >= 0
        _, labels_1d, counts = _compact_clusters(orig_rgb[opaque], label_map[opaque])
        return label_map, centroids, counts

    # Horizontal seam pairs
    ah = label_map[:, :-1]
    bh = label_map[:, 1:]
    vh = (ah >= 0) & (bh >= 0) & (ah != bh)
    dh = orig_rgb[:, :-1][vh] - orig_rgb[:, 1:][vh]
    dist_h = np.sqrt(np.sum((dh * dh) * _RGB_WEIGHTS[None, :], axis=1))

    # Vertical seam pairs
    av = label_map[:-1, :]
    bv = label_map[1:, :]
    vv = (av >= 0) & (bv >= 0) & (av != bv)
    dv = orig_rgb[:-1, :][vv] - orig_rgb[1:, :][vv]
    dist_v = np.sqrt(np.sum((dv * dv) * _RGB_WEIGHTS[None, :], axis=1))

    a_all = np.concatenate([ah[vh], av[vv]])
    b_all = np.concatenate([bh[vh], bv[vv]])
    d_all = np.concatenate([dist_h, dist_v])

    if a_all.size == 0:
        opaque = label_map >= 0
        c_new, l_new, cnt_new = _compact_clusters(orig_rgb[opaque], label_map[opaque])
        out_map = np.full_like(label_map, -1)
        out_map[opaque] = l_new
        return out_map, c_new, cnt_new

    lo = np.minimum(a_all, b_all).astype(np.int64)
    hi = np.maximum(a_all, b_all).astype(np.int64)
    keys = lo * k + hi

    order = np.argsort(keys)
    keys_s = keys[order]
    d_s = d_all[order]

    uniq_keys, starts, seg_counts = np.unique(keys_s, return_index=True, return_counts=True)

    # Union-Find
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int):
        rx, ry = find(x), find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for key_val, start, cnt in zip(uniq_keys, starts, seg_counts):
        if int(cnt) < 4:
            continue
        ca = int(key_val // k)
        cb = int(key_val % k)
        ds = d_s[int(start) : int(start + cnt)]
        med_d = float(np.median(ds))
        p80_d = float(np.percentile(ds, 80))
        diff_c = centroids[ca] - centroids[cb]
        c_dist = float(np.sqrt(np.sum((diff_c * diff_c) * _RGB_WEIGHTS)))

        # Merge if colors are already nearly identical OR transition continuously across the seam
        if c_dist <= edge_tol or (
            med_d <= edge_tol
            and p80_d <= edge_tol * 2.2
            and med_d <= 0.45 * c_dist
        ):
            union(ca, cb)

    root_lut = np.array([find(i) for i in range(k)], dtype=np.int32)
    opaque = label_map >= 0
    merged_1d = root_lut[label_map[opaque]]
    new_centroids, compact_1d, new_counts = _compact_clusters(orig_rgb[opaque], merged_1d)
    out_map = np.full_like(label_map, -1)
    out_map[opaque] = compact_1d
    return out_map, new_centroids, new_counts


def _quantize_image(
    rgba: np.ndarray,
    alpha_threshold: float,
    quantize_mode: str,
    num_colors: int,
    max_colors: int,
    color_tolerance: float,
    min_area_pct: float,
    merge_gradients: bool,
    gradient_edge_tol: float,
):
    h, w, _ = rgba.shape
    orig_rgb = rgba[..., :3].astype(np.float32)
    opaque_mask = rgba[..., 3] >= alpha_threshold
    points = orig_rgb[opaque_mask]
    if points.shape[0] == 0:
        raise ValueError("No opaque pixels found above the alpha threshold.")

    k_init = num_colors if quantize_mode == "FIXED" else max_colors
    k_init = max(1, min(k_init, points.shape[0]))
    centroids, labels_1d, counts = _kmeans_weighted(points, k_init)

    if quantize_mode == "AUTO":
        while centroids.shape[0] > 1:
            diff = centroids[:, None, :] - centroids[None, :, :]
            dmat = np.sqrt(np.sum((diff * diff) * _RGB_WEIGHTS[None, None, :], axis=2))
            np.fill_diagonal(dmat, np.inf)
            i, j = divmod(int(np.argmin(dmat)), centroids.shape[0])
            if dmat[i, j] > color_tolerance:
                break
            if i > j:
                i, j = j, i
            labels_1d, centroids, counts = _merge_closest_pair(labels_1d, centroids, counts, i, j)

    label_map = np.full((h, w), -1, dtype=np.int32)
    label_map[opaque_mask] = labels_1d

    # Re-unite K-Means slices that belong to continuous gradients BEFORE noise pruning
    if merge_gradients and centroids.shape[0] > 1:
        label_map, centroids, counts = _merge_gradient_clusters(
            orig_rgb, label_map, centroids, gradient_edge_tol
        )
        labels_1d = label_map[opaque_mask]

    if min_area_pct > 0.0:
        min_px = max(1, int(round(points.shape[0] * (min_area_pct / 100.0))))
        while centroids.shape[0] > 1:
            smallest = int(np.argmin(counts))
            if counts[smallest] >= min_px:
                break
            diff = centroids - centroids[smallest][None, :]
            dists = np.sum((diff * diff) * _RGB_WEIGHTS[None, :], axis=1)
            dists[smallest] = np.inf
            target = int(np.argmin(dists))
            i, j = (target, smallest) if target < smallest else (smallest, target)
            labels_1d, centroids, counts = _merge_closest_pair(labels_1d, centroids, counts, i, j)

    centroids, labels_1d, counts = _compact_clusters(points, labels_1d)
    label_map = np.full((h, w), -1, dtype=np.int32)
    label_map[opaque_mask] = labels_1d
    return label_map, centroids, counts


def _edt_clamped(mask: np.ndarray, spread: int) -> np.ndarray:
    h, w = mask.shape
    if not np.any(mask):
        return np.full((h, w), float(spread), dtype=np.float32)
    if np.all(mask):
        return np.zeros((h, w), dtype=np.float32)

    big = w + h + 10
    cols = np.arange(w, dtype=np.int32)[None, :]
    left = np.maximum.accumulate(np.where(mask, cols, -big), axis=1)
    right = np.minimum.accumulate(np.where(mask, cols, w + big)[:, ::-1], axis=1)[:, ::-1]
    dx = np.minimum((cols - left).astype(np.float32), (right - cols).astype(np.float32))
    dx = np.minimum(dx, float(spread + 1))
    d1 = dx * dx

    max_sq = float(spread * spread)
    best = np.minimum(d1, max_sq)
    for dy in range(1, spread + 1):
        dy_sq = float(dy * dy)
        if dy_sq >= max_sq:
            break
        best[dy:] = np.minimum(best[dy:], d1[:-dy] + dy_sq)
        best[:-dy] = np.minimum(best[:-dy], d1[dy:] + dy_sq)
    return np.sqrt(best, dtype=np.float32)


def _compute_sdf(mask: np.ndarray, spread: int) -> np.ndarray:
    s = max(2, int(spread))
    dist_out = _edt_clamped(mask, s)
    dist_in = _edt_clamped(~mask, s)
    return np.clip(0.5 + (dist_in - dist_out) / (2.0 * float(s)), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Gradient Detection, Pull-Push Color Field & Adaptive Quadtree Subdivision
# ---------------------------------------------------------------------------

def _build_pull_push_color_field(orig_rgb: np.ndarray, own_mask: np.ndarray) -> np.ndarray:
    """
    Keeps exact original RGB inside own_mask and smoothly extrapolates colors into
    outside/occluded pixels via a coarse-to-fine pull-push pyramid (no dark halos).
    """
    h, w, _ = orig_rgb.shape
    w0 = own_mask.astype(np.float32)
    c0 = orig_rgb.astype(np.float32) * w0[..., None]
    pyr = [(c0, w0)]

    ch, cw = h, w
    while ch > 1 or cw > 1:
        pc, pw = pyr[-1]
        nh = (ch + 1) // 2
        nw = (cw + 1) // 2
        pad_h = nh * 2 - ch
        pad_w = nw * 2 - cw
        if pad_h or pad_w:
            pc = np.pad(pc, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
            pw = np.pad(pw, ((0, pad_h), (0, pad_w)), mode="constant")
        pc2 = pc.reshape(nh, 2, nw, 2, 3)
        pw2 = pw.reshape(nh, 2, nw, 2)
        w_sum = pw2.sum(axis=(1, 3))
        c_sum = pc2.sum(axis=(1, 3))
        valid = w_sum > 1e-6
        nc = np.zeros((nh, nw, 3), dtype=np.float32)
        nc[valid] = c_sum[valid] / w_sum[valid, None]
        pyr.append((nc, valid.astype(np.float32)))
        ch, cw = nh, nw

    filled_c, _ = pyr[-1]
    for level in range(len(pyr) - 2, -1, -1):
        fc, fw = pyr[level]
        th, tw = fw.shape
        up = np.repeat(np.repeat(filled_c, 2, axis=0), 2, axis=1)[:th, :tw]
        valid = fw > 1e-6
        out = up.copy()
        out[valid] = orig_rgb[valid] if level == 0 else fc[valid]
        filled_c = out
    return np.clip(filled_c, 0.0, 1.0)


def _bilinear_sample_rgb(field: np.ndarray, u_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
    h, w, _ = field.shape
    fx = np.clip(u_arr * float(w) - 0.5, 0.0, float(w - 1))
    fy = np.clip(v_arr * float(h) - 0.5, 0.0, float(h - 1))
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[:, None].astype(np.float32)
    wy = (fy - y0)[:, None].astype(np.float32)
    top = field[y0, x0] * (1.0 - wx) + field[y0, x1] * wx
    bot = field[y1, x0] * (1.0 - wx) + field[y1, x1] * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0.0, 1.0)


def _classify_and_fit_layer(
    orig_rgb: np.ndarray,
    own_mask: np.ndarray,
    mean_srgb: np.ndarray,
    detect_tol: float,
    fit_tol: float,
):
    """
    Returns (kind, plane_coef, corners_in_gamut):
      - kind = 'FLAT' | 'LINEAR' | 'COMPLEX'
      - plane_coef: (3, 3) matrix mapping [u, v, 1] -> [R, G, B]
      - corners_in_gamut: True if linear plane stays inside [0, 1] at quad corners
    """
    h, w, _ = orig_rgb.shape
    yx = np.argwhere(own_mask)
    if yx.shape[0] < 4:
        return "FLAT", None, False

    if yx.shape[0] > 20000:
        rng = np.random.default_rng(7)
        yx = yx[rng.choice(yx.shape[0], size=20000, replace=False)]

    ys = yx[:, 0].astype(np.float32)
    xs = yx[:, 1].astype(np.float32)
    cols = orig_rgb[yx[:, 0], yx[:, 1]].astype(np.float32)

    diff = cols - mean_srgb[None, :]
    dev = np.sqrt(np.sum((diff * diff) * _RGB_WEIGHTS[None, :], axis=1))
    spread = float(np.percentile(dev, 95)) if dev.size >= 8 else float(np.max(dev))
    if spread <= detect_tol:
        return "FLAT", None, False

    u = (xs + 0.5) / float(w)
    v = (ys + 0.5) / float(h)
    A = np.column_stack([u, v, np.ones_like(u)])
    coef, _, _, _ = np.linalg.lstsq(A, cols, rcond=None)
    pred = A @ coef
    res = cols - pred
    resid = np.sqrt(np.sum((res * res) * _RGB_WEIGHTS[None, :], axis=1))
    p95_res = float(np.percentile(resid, 95)) if resid.size >= 8 else float(np.max(resid))

    corners_A = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
        dtype=np.float32,
    )
    corners_rgb = corners_A @ coef
    in_gamut = bool(np.all(corners_rgb >= -0.02) and np.all(corners_rgb <= 1.02))

    if p95_res <= fit_tol:
        return "LINEAR", coef.astype(np.float32), in_gamut
    return "COMPLEX", coef.astype(np.float32), False


def _adaptive_quadtree_leaves(
    orig_rgb: np.ndarray,
    own_mask: np.ndarray,
    filled_rgb: np.ndarray,
    fit_tol: float,
    max_depth: int,
):
    """
    Splits cells ONLY where the layer's own_mask pixels deviate from bilinear
    interpolation of the cell's 4 corners beyond fit_tol.
    Returns (grid_N, list_of_(x0, y0, x1, y1)).
    """
    h, w, _ = orig_rgb.shape
    N = 1 << max_depth
    leaves = []
    stack = [(0, 0, N, N, 0)]

    while stack:
        x0, y0, x1, y1, depth = stack.pop()
        if depth >= max_depth or (x1 - x0) <= 1:
            leaves.append((x0, y0, x1, y1))
            continue

        u0, u1 = x0 / float(N), x1 / float(N)
        v0, v1 = y0 / float(N), y1 / float(N)
        px0 = max(0, int(np.floor(u0 * w)))
        px1 = min(w, int(np.ceil(u1 * w)))
        py0 = max(0, int(np.floor(v0 * h)))
        py1 = min(h, int(np.ceil(v1 * h)))

        if px1 <= px0 or py1 <= py0:
            leaves.append((x0, y0, x1, y1))
            continue

        own_sub = own_mask[py0:py1, px0:px1]
        if not np.any(own_sub):
            leaves.append((x0, y0, x1, y1))
            continue

        # Sample 4 corners from smooth filled_rgb field
        cu = np.array([u0, u1, u0, u1], dtype=np.float32)
        cv = np.array([v0, v0, v1, v1], dtype=np.float32)
        c00, c10, c01, c11 = _bilinear_sample_rgb(filled_rgb, cu, cv)

        xs = np.arange(px0, px1, dtype=np.float32)
        ys = np.arange(py0, py1, dtype=np.float32)
        tu = np.clip(((xs + 0.5) / float(w) - u0) / max(u1 - u0, 1e-6), 0.0, 1.0)[None, :, None]
        tv = np.clip(((ys + 0.5) / float(h) - v0) / max(v1 - v0, 1e-6), 0.0, 1.0)[:, None, None]

        top = c00[None, None, :] * (1.0 - tu) + c10[None, None, :] * tu
        bot = c01[None, None, :] * (1.0 - tu) + c11[None, None, :] * tu
        interp = top * (1.0 - tv) + bot * tv

        diff = orig_rgb[py0:py1, px0:px1][own_sub] - interp[own_sub]
        err = np.sqrt(np.sum((diff * diff) * _RGB_WEIGHTS[None, :], axis=1))
        score = float(np.percentile(err, 95)) if err.size >= 8 else float(np.max(err))

        if score > fit_tol:
            mx = (x0 + x1) // 2
            my = (y0 + y1) // 2
            nd = depth + 1
            stack.append((x0, y0, mx, my, nd))
            stack.append((mx, y0, x1, my, nd))
            stack.append((x0, my, mx, y1, nd))
            stack.append((mx, my, x1, y1, nd))
        else:
            leaves.append((x0, y0, x1, y1))

    return N, leaves


def _quadtree_to_crackfree_mesh(
    name: str,
    world_w: float,
    world_h: float,
    N: int,
    leaves,
) -> bpy.types.Mesh:
    """
    Converts arbitrary-depth quadtree leaves into a 100% crack-free triangle mesh.
    Edges with T-junction vertices are fan-triangulated around the leaf center.
    """
    used = set()
    for x0, y0, x1, y1 in leaves:
        used.add((x0, y0))
        used.add((x1, y0))
        used.add((x1, y1))
        used.add((x0, y1))

    by_y = {}
    by_x = {}
    for vx, vy in used:
        by_y.setdefault(vy, []).append(vx)
        by_x.setdefault(vx, []).append(vy)
    for arr in by_y.values():
        arr.sort()
    for arr in by_x.values():
        arr.sort()

    vert_idx = {}
    verts = []

    def get_vid(gx: int, gy: int) -> int:
        key = (gx, gy)
        vid = vert_idx.get(key)
        if vid is None:
            u = gx / float(N)
            v = gy / float(N)
            vid = len(verts)
            vert_idx[key] = vid
            verts.append(((u - 0.5) * world_w, (v - 0.5) * world_h, 0.0))
        return vid

    faces = []
    for x0, y0, x1, y1 in leaves:
        xs_b = by_y[y0]
        ring = [(x, y0) for x in xs_b[bisect_left(xs_b, x0) : bisect_right(xs_b, x1) - 1]]
        ys_r = by_x[x1]
        ring.extend((x1, y) for y in ys_r[bisect_left(ys_r, y0) : bisect_right(ys_r, y1) - 1])
        xs_t = by_y[y1]
        ring.extend((x, y1) for x in reversed(xs_t[bisect_left(xs_t, x0) + 1 : bisect_right(xs_t, x1)]))
        ys_l = by_x[x0]
        ring.extend((x0, y) for y in reversed(ys_l[bisect_left(ys_l, y0) + 1 : bisect_right(ys_l, y1)]))

        rids = [get_vid(gx, gy) for gx, gy in ring]
        if len(rids) == 4:
            faces.append((rids[0], rids[1], rids[2]))
            faces.append((rids[0], rids[2], rids[3]))
        else:
            cid = get_vid((x0 + x1) // 2, (y0 + y1) // 2)
            rn = len(rids)
            for i in range(rn):
                faces.append((cid, rids[i], rids[(i + 1) % rn]))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    v_arr = mesh.vertices
    for loop in mesh.loops:
        co = v_arr[loop.vertex_index].co
        uv_layer.data[loop.index].uv = (co.x / world_w + 0.5, co.y / world_h + 0.5)
    mesh.update()
    return mesh


def _extract_uv_array(mesh: bpy.types.Mesh) -> np.ndarray:
    n_loops = len(mesh.loops)
    if n_loops == 0 or not mesh.uv_layers:
        return np.zeros((n_loops, 2), dtype=np.float32)
    uv_buf = np.empty(n_loops * 2, dtype=np.float32)
    mesh.uv_layers[0].data.foreach_get("uv", uv_buf)
    return uv_buf.reshape((n_loops, 2))


def _paint_mesh_vertex_colors(
    mesh: bpy.types.Mesh,
    paint_mode: str,
    flat_srgb,
    filled_rgb=None,
    plane_coef=None,
):
    """paint_mode: 'FLAT' | 'LINEAR_PLANE' | 'FIELD'."""
    if paint_mode == "FLAT" or (filled_rgb is None and plane_coef is None):
        _write_flat_vertex_color(mesh, flat_srgb, "Col")
        return

    uvs = _extract_uv_array(mesh)
    if paint_mode == "LINEAR_PLANE" and plane_coef is not None:
        A = np.column_stack([uvs[:, 0], uvs[:, 1], np.ones(uvs.shape[0], dtype=np.float32)])
        cols = np.clip(A @ plane_coef, 0.0, 1.0)
    else:
        cols = _bilinear_sample_rgb(filled_rgb, uvs[:, 0], uvs[:, 1])

    _write_vertex_colors_srgb(mesh, cols, "Col")


# ---------------------------------------------------------------------------
# Pure-NumPy Marching Squares + Smoothing + RDP + Point-in-Polygon
# ---------------------------------------------------------------------------

_MS_TABLE = {
    0: (),
    1: (("B", "L"),),
    2: (("R", "B"),),
    3: (("R", "L"),),
    4: (("T", "R"),),
    6: (("T", "B"),),
    7: (("T", "L"),),
    8: (("L", "T"),),
    9: (("B", "T"),),
    11: (("R", "T"),),
    12: (("L", "R"),),
    13: (("B", "R"),),
    14: (("L", "B"),),
    15: (),
}


def _edge_key_and_pos(edge: str, r: int, c: int, bl: float, br: float, tr: float, tl: float, level: float):
    def _interp(v0: float, v1: float) -> float:
        denom = v1 - v0
        if abs(denom) < 1e-12:
            return 0.5
        t = (level - v0) / denom
        return 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)

    if edge == "B":
        return ("H", r, c), (c + _interp(bl, br), float(r))
    if edge == "T":
        return ("H", r + 1, c), (c + _interp(tl, tr), float(r + 1))
    if edge == "L":
        return ("V", r, c), (float(c), r + _interp(bl, tl))
    return ("V", r, c + 1), (float(c + 1), r + _interp(br, tr))


def _marching_squares_loops(sdf_padded: np.ndarray, level: float = 0.5):
    field = sdf_padded.astype(np.float32, copy=True)
    field[np.abs(field - level) < 1e-6] = level + 1e-6

    bl_a = field[:-1, :-1]
    br_a = field[:-1, 1:]
    tr_a = field[1:, 1:]
    tl_a = field[1:, :-1]

    codes = (
        (bl_a >= level).astype(np.uint8)
        | ((br_a >= level).astype(np.uint8) << 1)
        | ((tr_a >= level).astype(np.uint8) << 2)
        | ((tl_a >= level).astype(np.uint8) << 3)
    )
    active = np.argwhere((codes != 0) & (codes != 15))
    if active.shape[0] == 0:
        return []

    adj = {}
    pos = {}
    for r_np, c_np in active:
        r, c = int(r_np), int(c_np)
        code = int(codes[r, c])
        bl, br, tr, tl = float(bl_a[r, c]), float(br_a[r, c]), float(tr_a[r, c]), float(tl_a[r, c])

        if code == 5:
            segs = (("T", "L"), ("B", "R")) if 0.25 * (bl + br + tr + tl) >= level else (("B", "L"), ("T", "R"))
        elif code == 10:
            segs = (("L", "B"), ("R", "T")) if 0.25 * (bl + br + tr + tl) >= level else (("R", "B"), ("L", "T"))
        else:
            segs = _MS_TABLE[code]

        for e_start, e_end in segs:
            k0, p0 = _edge_key_and_pos(e_start, r, c, bl, br, tr, tl, level)
            k1, p1 = _edge_key_and_pos(e_end, r, c, bl, br, tr, tl, level)
            adj[k0] = k1
            if k0 not in pos:
                pos[k0] = p0
            if k1 not in pos:
                pos[k1] = p1

    loops = []
    while adj:
        start_key = next(iter(adj))
        pts = []
        curr = start_key
        while curr in adj:
            nxt = adj.pop(curr)
            px, py = pos[curr]
            pts.append((px - 0.5, py - 0.5))
            curr = nxt
            if curr == start_key:
                break
        if len(pts) >= 3:
            loops.append(np.asarray(pts, dtype=np.float64))
    return loops


def _smooth_closed_loop(pts: np.ndarray, iters: int) -> np.ndarray:
    out = pts
    for _ in range(iters):
        if out.shape[0] < 3:
            break
        out = 0.25 * np.roll(out, 1, axis=0) + 0.5 * out + 0.25 * np.roll(out, -1, axis=0)
    return out


def _rdp_open(pts: np.ndarray, epsilon: float) -> np.ndarray:
    n = pts.shape[0]
    if n <= 2 or epsilon <= 0.0:
        return pts

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    eps2 = epsilon * epsilon

    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        a, b = pts[s], pts[e]
        ab = b - a
        ab_len2 = float(ab[0] * ab[0] + ab[1] * ab[1])
        mid = pts[s + 1 : e]
        ap = mid - a[None, :]
        if ab_len2 < 1e-12:
            d2 = np.sum(ap * ap, axis=1)
        else:
            t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab_len2, 0.0, 1.0)
            diff = mid - (a[None, :] + t[:, None] * ab[None, :])
            d2 = np.sum(diff * diff, axis=1)
        idx_rel = int(np.argmax(d2))
        if d2[idx_rel] > eps2:
            split = s + 1 + idx_rel
            keep[split] = True
            stack.append((s, split))
            stack.append((split, e))

    return pts[keep]


def _simplify_closed_loop(pts: np.ndarray, epsilon: float) -> np.ndarray:
    if epsilon <= 0.0 or pts.shape[0] <= 4:
        return pts
    far = int(np.argmax(np.sum((pts - pts[0][None, :]) ** 2, axis=1)))
    if far == 0:
        return pts
    half1 = _rdp_open(pts[: far + 1], epsilon)
    half2 = _rdp_open(np.vstack([pts[far:], pts[0:1]]), epsilon)
    return np.vstack([half1[:-1], half2[:-1]])


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _prep_loops_for_evenodd(world_loops):
    data = []
    for lp in world_loops:
        xs = [p[0] for p in lp]
        ys = [p[1] for p in lp]
        data.append((min(xs), max(xs), min(ys), max(ys), xs, ys, len(lp)))
    return data


def _point_in_loops_evenodd(px: float, py: float, loops_data) -> bool:
    inside = False
    for minx, maxx, miny, maxy, xs, ys, n in loops_data:
        if px < minx or px > maxx or py < miny or py > maxy:
            continue
        j = n - 1
        for i in range(n):
            yi, yj = ys[i], ys[j]
            if (yi > py) != (yj > py):
                if px < (xs[j] - xs[i]) * (py - yi) / (yj - yi) + xs[i]:
                    inside = not inside
            j = i
    return inside


def _collect_interior_steiner_points(
    N: int,
    leaves,
    sdf_pad: np.ndarray,
    sdf_spread: int,
    img_w: int,
    img_h: int,
    world_w: float,
    world_h: float,
    loops_data,
    min_edge_margin_px: float,
):
    pts_uv = set()
    for x0, y0, x1, y1 in leaves:
        pts_uv.add((x0, y0))
        pts_uv.add((x1, y0))
        pts_uv.add((x1, y1))
        pts_uv.add((x0, y1))

    result = []
    seen_xy = set()
    for gx, gy in pts_uv:
        u = gx / float(N)
        v = gy / float(N)
        if u <= 0.0 or u >= 1.0 or v <= 0.0 or v >= 1.0:
            continue
        # Sample padded SDF to keep points safely away from contour edges
        cx = int(np.clip(round(u * img_w + 0.5), 0, img_w + 1))
        cy = int(np.clip(round(v * img_h + 0.5), 0, img_h + 1))
        dist_px = (float(sdf_pad[cy, cx]) - 0.5) * 2.0 * float(sdf_spread)
        if dist_px < min_edge_margin_px:
            continue

        wx = (u - 0.5) * world_w
        wy = (v - 0.5) * world_h
        if not _point_in_loops_evenodd(wx, wy, loops_data):
            continue
        key = (round(wx, 5), round(wy, 5))
        if key not in seen_xy:
            seen_xy.add(key)
            result.append(Vector((wx, wy)))

    return result


# ---------------------------------------------------------------------------
# Blender datablock builders
# ---------------------------------------------------------------------------

def _create_sdf_image(
    name: str,
    sdf: np.ndarray,
    output_dir: str = "",
    save_png: bool = False,
    pack: bool = True,
    alpha_channel_mode: bool = False,
) -> bpy.types.Image:
    h, w = sdf.shape
    existing = bpy.data.images.get(name)
    if existing is not None:
        bpy.data.images.remove(existing)

    img = bpy.data.images.new(name=name, width=w, height=h, alpha=alpha_channel_mode, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"

    rgba = np.empty((h, w, 4), dtype=np.float32)
    if alpha_channel_mode:
        rgba[..., 0] = 1.0
        rgba[..., 1] = 1.0
        rgba[..., 2] = 1.0
        rgba[..., 3] = sdf
    else:
        rgba[..., 0] = sdf
        rgba[..., 1] = sdf
        rgba[..., 2] = sdf
        rgba[..., 3] = 1.0

    img.pixels.foreach_set(np.ascontiguousarray(rgba.ravel()))

    if save_png and output_dir:
        sdf_dir = os.path.join(bpy.path.abspath(output_dir), "sdf")
        os.makedirs(sdf_dir, exist_ok=True)
        img.filepath_raw = os.path.join(sdf_dir, f"{name}.png")
        img.file_format = "PNG"
        img.save()

    if pack:
        try:
            img.pack()
        except Exception:
            pass
    return img


def _build_simple_quad_mesh(name: str, world_w: float, world_h: float) -> bpy.types.Mesh:
    hw, hh = world_w * 0.5, world_h * 0.5
    verts = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]
    faces = [(0, 1, 2), (0, 2, 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for i, uv in enumerate(uvs):
        uv_layer.data[i].uv = uv
    mesh.update()
    return mesh


def _build_contour_mesh(
    name: str,
    loops_px,
    img_w: int,
    img_h: int,
    world_w: float,
    world_h: float,
    extrude_depth: float,
    smooth_iters: int,
    simplify_epsilon: float,
    min_loop_area: float,
    sdf_pad=None,
    sdf_spread=24,
    qt_info=None,
) -> bpy.types.Mesh:
    processed = []
    for raw in loops_px:
        loop = _smooth_closed_loop(raw, smooth_iters) if smooth_iters > 0 else raw
        loop = _simplify_closed_loop(loop, simplify_epsilon) if simplify_epsilon > 0.0 else loop
        if loop.shape[0] < 3 or abs(_signed_area(loop)) < min_loop_area:
            continue
        processed.append(loop)

    if not processed:
        return None

    world_loops = []
    loops_vec = []
    flat_coords = []
    for loop in processed:
        wlp = []
        vlp = []
        for px, py in loop:
            wx = (float(px) / float(img_w) - 0.5) * world_w
            wy = (float(py) / float(img_h) - 0.5) * world_h
            wlp.append((wx, wy))
            v = Vector((wx, wy, 0.0))
            vlp.append(v)
            flat_coords.append(v)
        world_loops.append(wlp)
        loops_vec.append(vlp)

    verts_out = None
    tris = None

    # Use Constrained Delaunay Triangulation when injecting interior gradient vertices
    if qt_info is not None and sdf_pad is not None:
        N, leaves = qt_info
        loops_data = _prep_loops_for_evenodd(world_loops)
        margin_px = max(2.0, simplify_epsilon + 1.0)
        steiner = _collect_interior_steiner_points(
            N, leaves, sdf_pad, sdf_spread, img_w, img_h, world_w, world_h, loops_data, margin_px
        )
        if steiner:
            cdt_verts = []
            cdt_edges = []
            for wlp in world_loops:
                base = len(cdt_verts)
                n_lp = len(wlp)
                for wx, wy in wlp:
                    cdt_verts.append(Vector((wx, wy)))
                for i in range(n_lp):
                    cdt_edges.append((base + i, base + (i + 1) % n_lp))
            cdt_verts.extend(steiner)
            try:
                out_v, _, out_f, _, _, _ = geometry.delaunay_2d_cdt(cdt_verts, cdt_edges, [], 0, 1e-6)
                kept_tris = []
                for tri in out_f:
                    if len(tri) != 3:
                        continue
                    v0, v1, v2 = out_v[tri[0]], out_v[tri[1]], out_v[tri[2]]
                    cx = (v0.x + v1.x + v2.x) / 3.0
                    cy = (v0.y + v1.y + v2.y) / 3.0
                    if _point_in_loops_evenodd(cx, cy, loops_data):
                        kept_tris.append((tri[0], tri[1], tri[2]))
                if kept_tris:
                    verts_out = [Vector((v.x, v.y, 0.0)) for v in out_v]
                    tris = kept_tris
            except Exception:
                verts_out = None
                tris = None

    if tris is None:
        tris = geometry.tessellate_polygon(loops_vec)
        verts_out = flat_coords
    if not tris:
        return None

    bm = bmesh.new()
    try:
        bm_verts = [bm.verts.new(co) for co in verts_out]
        bm.verts.ensure_lookup_table()
        for i0, i1, i2 in tris:
            if i0 == i1 or i1 == i2 or i0 == i2:
                continue
            try:
                f = bm.faces.new((bm_verts[i0], bm_verts[i1], bm_verts[i2]))
                if f.normal.z < 0.0:
                    f.normal_flip()
            except ValueError:
                continue

        unused = [v for v in bm.verts if not v.link_faces]
        if unused:
            bmesh.ops.delete(bm, geom=unused, context="VERTS")
        if not bm.faces:
            return None

        if extrude_depth > 1e-6:
            res = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
            ext_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
            bmesh.ops.translate(bm, verts=ext_verts, vec=(0.0, 0.0, extrude_depth))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

        uv_layer = bm.loops.layers.uv.verify()
        for face in bm.faces:
            for loop in face.loops:
                loop[uv_layer].uv = (loop.vert.co.x / world_w + 0.5, loop.vert.co.y / world_h + 0.5)

        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()

    mesh.update()
    return mesh


def _build_sdf_quad_material(mat_name, sdf_img, srgb_rgb, threshold, softness):
    mat = bpy.data.materials.new(name=mat_name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    bsdf.inputs["Roughness"].default_value = 0.85

    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    vcol.location = (-260, 160)

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = sdf_img
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    tex.location = (-460, -140)

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.location = (-680, -140)
    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    if softness <= 1e-5:
        cmp_node = nt.nodes.new("ShaderNodeMath")
        cmp_node.operation = "GREATER_THAN"
        cmp_node.inputs[1].default_value = threshold
        cmp_node.location = (-80, -140)
        nt.links.new(tex.outputs["Color"], cmp_node.inputs[0])
        nt.links.new(cmp_node.outputs["Value"], bsdf.inputs["Alpha"])
        _set_material_transparency_mode(mat, blended=False)
    else:
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = max(0.0, threshold - softness)
        mr.inputs["From Max"].default_value = min(1.0, threshold + softness)
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        mr.location = (-80, -140)
        nt.links.new(tex.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Alpha"])
        _set_material_transparency_mode(mat, blended=True)

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    mat.diffuse_color = _srgb_to_linear_rgba((*srgb_rgb, 1.0))
    return mat


def _build_contour_material(mat_name, srgb_rgb, sdf_img=None, sdf_mode="NONE", bump_strength=0.35, bump_distance=0.02):
    mat = bpy.data.materials.new(name=mat_name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    bsdf.inputs["Roughness"].default_value = 0.65

    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    vcol.location = (-220, 140)
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    if sdf_img is not None and sdf_mode == "BUMP":
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = sdf_img
        tex.interpolation = "Linear"
        tex.extension = "EXTEND"
        tex.location = (-440, -180)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (-80, -180)
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = bump_distance
        nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    mat.diffuse_color = _srgb_to_linear_rgba((*srgb_rgb, 1.0))
    return mat


# ---------------------------------------------------------------------------
# Export helpers (Blender 4.2+ / 5.x)
# ---------------------------------------------------------------------------

def _export_selected(filepath: str, fmt: str):
    if fmt in ("GLB", "GLTF_SEPARATE"):
        rna_keys = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
        kwargs = {
            "filepath": filepath,
            "export_format": fmt,
            "use_selection": True,
            "export_materials": "EXPORT",
            "export_texcoords": True,
            "export_normals": True,
            "export_apply": True,
        }
        if "export_vertex_color" in rna_keys:
            kwargs["export_vertex_color"] = "MATERIAL"
            if "export_all_vertex_colors" in rna_keys:
                kwargs["export_all_vertex_colors"] = False
        elif "export_colors" in rna_keys:
            kwargs["export_colors"] = True
        bpy.ops.export_scene.gltf(**kwargs)
    elif fmt == "OBJ":
        rna_keys = set(bpy.ops.wm.obj_export.get_rna_type().properties.keys())
        kwargs = {
            "filepath": filepath,
            "export_selected_objects": True,
            "apply_modifiers": True,
            "export_uv": True,
            "export_normals": True,
            "export_materials": True,
        }
        if "export_colors" in rna_keys:
            kwargs["export_colors"] = True
        bpy.ops.wm.obj_export(**kwargs)
    elif fmt == "FBX":
        rna_keys = set(bpy.ops.export_scene.fbx.get_rna_type().properties.keys())
        kwargs = {
            "filepath": filepath,
            "use_selection": True,
            "path_mode": "COPY",
            "embed_textures": True,
        }
        if "colors_type" in rna_keys:
            kwargs["colors_type"] = "SRGB"
        bpy.ops.export_scene.fbx(**kwargs)


def _format_ext(fmt: str) -> str:
    return {"GLB": ".glb", "GLTF_SEPARATE": ".gltf", "OBJ": ".obj", "FBX": ".fbx"}[fmt]


def _save_layer_sdf_pngs(layer_objs, output_dir: str):
    sdf_dir = os.path.join(output_dir, "sdf")
    os.makedirs(sdf_dir, exist_ok=True)
    saved = 0
    for obj in layer_objs:
        img_name = obj.get("png2sdf_sdf_image", "")
        img = bpy.data.images.get(img_name) if img_name else None
        if img is None:
            continue
        img.filepath_raw = os.path.join(sdf_dir, f"{img.name}.png")
        img.file_format = "PNG"
        img.save()
        saved += 1
    return saved


def _prepare_gltf_sdf_materials(layer_objs):
    records = []
    temp_images = []
    for obj in layer_objs:
        if obj.get("png2sdf_pipeline") != "SDF_QUAD" or not obj.data.materials:
            continue
        mat = obj.data.materials[0]
        if mat is None or mat.node_tree is None:
            continue
        img_name = obj.get("png2sdf_sdf_image", "")
        sdf_img = bpy.data.images.get(img_name) if img_name else None
        if sdf_img is None:
            continue

        w, h = sdf_img.size[0], sdf_img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        sdf_img.pixels.foreach_get(buf)
        sdf_gray = buf.reshape((h, w, 4))[..., 0]

        tmp_img = _create_sdf_image(f"__tmp_gltf_{sdf_img.name}", sdf_gray, pack=True, alpha_channel_mode=True)
        temp_images.append(tmp_img)

        temp_mat = bpy.data.materials.new(name=f"{mat.name}_gltf")
        nt = _ensure_node_tree(temp_mat)
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = tmp_img
        tex.interpolation = "Linear"
        tex.extension = "EXTEND"

        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        fac_in, a_in, b_in, res_out = _get_mix_rgba_sockets(mix)
        fac_in.default_value = 1.0

        nt.links.new(tex.outputs["Color"], a_in)
        nt.links.new(vcol.outputs["Color"], b_in)
        nt.links.new(res_out, bsdf.inputs["Base Color"])
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
        _set_material_transparency_mode(temp_mat, blended=True)

        records.append((obj, mat, temp_mat))
        obj.data.materials[0] = temp_mat
    return records, temp_images


def _restore_gltf_sdf_materials(records, temp_images):
    for obj, orig_mat, temp_mat in records:
        if obj and obj.data and obj.data.materials:
            obj.data.materials[0] = orig_mat
        if temp_mat and temp_mat.name in bpy.data.materials:
            bpy.data.materials.remove(temp_mat)
    for tmp_img in temp_images:
        if tmp_img and tmp_img.name in bpy.data.images:
            bpy.data.images.remove(tmp_img)


def _find_layer_objects(context):
    active_col = context.scene.png2sdf_props.last_collection
    candidates = []
    if active_col is not None and active_col.name in bpy.data.collections:
        candidates = [o for o in active_col.objects if o.type == "MESH" and o.get("png2sdf_role") == "layer"]
    if not candidates:
        candidates = [o for o in context.selected_objects if o.type == "MESH" and o.get("png2sdf_role") == "layer"]
    if not candidates:
        candidates = [o for o in context.scene.objects if o.type == "MESH" and o.get("png2sdf_role") == "layer"]
    candidates.sort(key=lambda o: int(o.get("png2sdf_index", 0)))
    return candidates


def _run_export(context, props, layer_objs):
    out_dir = bpy.path.abspath(props.output_dir)
    if not out_dir:
        raise ValueError("Please choose an Output Folder before exporting.")
    os.makedirs(out_dir, exist_ok=True)

    fmt = props.export_format
    ext = _format_ext(fmt)
    base_name = _sanitize_name(layer_objs[0].get("png2sdf_base_name", "layers"))

    if props.export_sdf_pngs:
        _save_layer_sdf_pngs(layer_objs, out_dir)

    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    prev_selected = list(context.selected_objects)
    prev_active = context.view_layer.objects.active
    orig_hidden = {o: o.hide_get() for o in layer_objs}
    orig_z = {o: o.location.z for o in layer_objs}
    swap_records, temp_images = [], []
    exported_count = 0

    try:
        for o in layer_objs:
            o.hide_set(False)
        if fmt in ("GLB", "GLTF_SEPARATE") and props.gltf_embed_sdf_texture:
            swap_records, temp_images = _prepare_gltf_sdf_materials(layer_objs)

        if props.export_individual:
            layers_dir = os.path.join(out_dir, "layers")
            os.makedirs(layers_dir, exist_ok=True)
            for o in layer_objs:
                bpy.ops.object.select_all(action="DESELECT")
                o.select_set(True)
                context.view_layer.objects.active = o
                if props.center_individual_z:
                    o.location.z = 0.0
                _export_selected(os.path.join(layers_dir, f"{o.name}{ext}"), fmt)
                o.location.z = orig_z[o]
                exported_count += 1

        if props.export_combined:
            bpy.ops.object.select_all(action="DESELECT")
            for o in layer_objs:
                o.location.z = orig_z[o]
                o.select_set(True)
            context.view_layer.objects.active = layer_objs[0]
            _export_selected(os.path.join(out_dir, f"{base_name}_combined{ext}"), fmt)
            exported_count += 1
    finally:
        if swap_records or temp_images:
            _restore_gltf_sdf_materials(swap_records, temp_images)
        for o, z_val in orig_z.items():
            o.location.z = z_val
        for o, was_hidden in orig_hidden.items():
            o.hide_set(was_hidden)
        bpy.ops.object.select_all(action="DESELECT")
        for o in prev_selected:
            if o and o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active

    return exported_count


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

class PNG2SDFProperties(bpy.types.PropertyGroup):
    image_path: bpy.props.StringProperty(
        name="PNG File",
        subtype="FILE_PATH",
    )
    process_max_size: bpy.props.IntProperty(
        name="Max Resolution",
        default=512,
        min=0,
        max=4096,
    )
    alpha_threshold: bpy.props.FloatProperty(
        name="Alpha Threshold",
        default=0.5,
        min=0.01,
        max=0.99,
    )
    quantize_mode: bpy.props.EnumProperty(
        name="Color Mode",
        items=(
            ("AUTO", "Auto-Reduce (Tolerance)", "Merge closest colors until reaching the fewest colors within tolerance"),
            ("FIXED", "Fixed Color Count", "Quantize image to an exact number of colors using K-Means"),
        ),
        default="AUTO",
    )
    num_colors: bpy.props.IntProperty(name="Color Count", default=6, min=1, max=64)
    max_colors: bpy.props.IntProperty(name="Initial Samples", default=24, min=2, max=64)
    color_tolerance: bpy.props.FloatProperty(
        name="Color Tolerance", default=0.16, min=0.01, max=0.80, precision=3
    )
    min_area_pct: bpy.props.FloatProperty(
        name="Min Area %", default=0.15, min=0.0, max=10.0, precision=2
    )

    # Gradient controls
    gradient_mode: bpy.props.EnumProperty(
        name="Gradient Painting",
        items=(
            ("AUTO", "Auto-Detect Gradients", "Detect flat vs linear vs complex gradients and subdivide only where needed"),
            ("FORCE_PAINT", "Paint Original Colors on All", "Sample original colors onto every layer with adaptive subdivision"),
            ("OFF", "Flat Colors Only", "Use one uniform solid vertex color per layer"),
        ),
        default="AUTO",
    )
    merge_gradient_bands: bpy.props.BoolProperty(
        name="Merge Smooth Gradient Bands",
        description="Unite adjacent quantized slices whose original border pixels transition smoothly",
        default=True,
    )
    gradient_edge_tol: bpy.props.FloatProperty(
        name="Smooth Seam Tolerance",
        description="Max original-pixel color jump across a border to treat it as one continuous gradient",
        default=0.08,
        min=0.01,
        max=0.30,
        precision=3,
    )
    gradient_detect_tol: bpy.props.FloatProperty(
        name="Flat vs Gradient Threshold",
        description="Color variation below this threshold stays a flat solid-color layer",
        default=0.035,
        min=0.005,
        max=0.20,
        precision=3,
    )
    gradient_fit_tol: bpy.props.FloatProperty(
        name="Gradient Fit Error",
        description="Lower values add more vertices where gradients curve (smoother, denser mesh)",
        default=0.030,
        min=0.005,
        max=0.20,
        precision=3,
    )
    gradient_max_depth: bpy.props.IntProperty(
        name="Max Subdiv Depth",
        description="Adaptive quadtree max depth (5 = up to 32x32 density locally, 6 = 64x64)",
        default=5,
        min=2,
        max=7,
    )

    pipeline: bpy.props.EnumProperty(
        name="Pipeline",
        items=(
            ("SDF_QUAD", "Flat Quads + SDF Shader", "Lightweight quad (or adaptive grid for gradients) + SDF alpha shader"),
            ("CONTOUR_MESH", "Contour-Traced / Extruded Mesh", "Marching Squares silhouette mesh + CDT interior gradient vertices"),
        ),
        default="SDF_QUAD",
    )
    mask_mode: bpy.props.EnumProperty(
        name="Layer Masks",
        items=(
            ("OVERLAP", "Overlapping (No Gaps)", "Lower layers extend behind foreground layers to seal seams"),
            ("CUTOUT", "Exact Cutout", "Each layer contains only pixels assigned strictly to its color"),
        ),
        default="OVERLAP",
    )
    stack_order: bpy.props.EnumProperty(
        name="Stack Order",
        items=(
            ("AREA_DESC", "Largest Back -> Smallest Front", "Good default for logos and illustrations"),
            ("LUMINANCE_DESC", "Lightest Back -> Darkest Front", "Places darker outlines/details in front"),
            ("LUMINANCE_ASC", "Darkest Back -> Lightest Front", "Places brighter highlights in front"),
        ),
        default="AREA_DESC",
    )
    world_width: bpy.props.FloatProperty(name="World Width", default=2.0, min=0.01, max=100.0)
    z_separation: bpy.props.FloatProperty(
        name="Z Separation", default=0.02, min=0.0, max=10.0, precision=4
    )
    sdf_spread: bpy.props.IntProperty(name="SDF Spread (px)", default=24, min=4, max=96)

    # Pipeline A
    sdf_threshold: bpy.props.FloatProperty(name="SDF Edge Threshold", default=0.5, min=0.05, max=0.95)
    sdf_softness: bpy.props.FloatProperty(
        name="SDF Edge Softness", default=0.015, min=0.0, max=0.25, precision=3
    )

    # Pipeline B
    extrude_depth: bpy.props.FloatProperty(
        name="Extrude Depth", default=0.02, min=0.0, max=5.0, precision=4
    )
    contour_smooth_iters: bpy.props.IntProperty(name="Smooth Passes", default=1, min=0, max=5)
    simplify_epsilon: bpy.props.FloatProperty(
        name="Simplify (px)", default=0.5, min=0.0, max=4.0, precision=2
    )
    min_loop_area: bpy.props.FloatProperty(name="Min Loop Area (px²)", default=4.0, min=0.0, max=500.0)
    contour_sdf_mode: bpy.props.EnumProperty(
        name="SDF Texture on Contour",
        items=(
            ("NONE", "None (Vertex Color Only)", "Pure vertex color material"),
            ("SAVE_ONLY", "Generate & Keep SDF", "Create/pack/save SDF textures alongside contour meshes"),
            ("BUMP", "Wire as Bump Relief", "Use the SDF texture as a Bump height map on the contour surface"),
        ),
        default="SAVE_ONLY",
    )
    bump_strength: bpy.props.FloatProperty(name="Bump Strength", default=0.35, min=0.0, max=1.0)
    bump_distance: bpy.props.FloatProperty(name="Bump Distance", default=0.02, min=0.0, max=0.5)

    # Generation & Export
    replace_existing: bpy.props.BoolProperty(name="Replace Previous Set", default=True)
    auto_export: bpy.props.BoolProperty(name="Auto-Export After Generate", default=False)
    output_dir: bpy.props.StringProperty(name="Output Folder", subtype="DIR_PATH")
    export_format: bpy.props.EnumProperty(
        name="Format",
        items=(
            ("GLB", "glTF Binary (.glb)", "Single self-contained file with textures & vertex colors"),
            ("GLTF_SEPARATE", "glTF Separate (.gltf)", "JSON + .bin + separate texture files"),
            ("OBJ", "Wavefront (.obj)", "OBJ/MTL with vertex colors"),
            ("FBX", "FBX (.fbx)", "FBX with embedded textures & vertex colors"),
        ),
        default="GLB",
    )
    export_individual: bpy.props.BoolProperty(name="Export Each Layer Separately", default=True)
    center_individual_z: bpy.props.BoolProperty(name="Reset Z=0 for Individual Files", default=False)
    export_combined: bpy.props.BoolProperty(name="Export Combined Stacked Model", default=True)
    export_sdf_pngs: bpy.props.BoolProperty(name="Save Grayscale SDF PNGs", default=True)
    gltf_embed_sdf_texture: bpy.props.BoolProperty(
        name="glTF: Embed SDF Alpha + Vertex Color", default=True
    )

    last_collection: bpy.props.PointerProperty(type=bpy.types.Collection)
    status_text: bpy.props.StringProperty(default="Ready.")


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class PNG2SDF_OT_generate(bpy.types.Operator):
    bl_idname = "png2sdf.generate"
    bl_label = "Generate SDF Layers"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.png2sdf_props
        if not props.image_path:
            self.report({"ERROR"}, "Please select a PNG file first.")
            return {"CANCELLED"}

        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            rgba = _load_png_rgba(props.image_path, props.process_max_size)
            orig_rgb = rgba[..., :3].astype(np.float32)
            merge_grads = props.gradient_mode != "OFF" and props.merge_gradient_bands
            label_map, centroids, counts = _quantize_image(
                rgba=rgba,
                alpha_threshold=props.alpha_threshold,
                quantize_mode=props.quantize_mode,
                num_colors=props.num_colors,
                max_colors=props.max_colors,
                color_tolerance=props.color_tolerance,
                min_area_pct=props.min_area_pct,
                merge_gradients=merge_grads,
                gradient_edge_tol=props.gradient_edge_tol,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        h, w = label_map.shape
        world_w = props.world_width
        world_h = world_w * (float(h) / float(w))

        num_layers = centroids.shape[0]
        order = list(range(num_layers))
        if props.stack_order == "AREA_DESC":
            order.sort(key=lambda i: int(counts[i]), reverse=True)
        elif props.stack_order == "LUMINANCE_DESC":
            order.sort(key=lambda i: _luminance_srgb(centroids[i]), reverse=True)
        elif props.stack_order == "LUMINANCE_ASC":
            order.sort(key=lambda i: _luminance_srgb(centroids[i]), reverse=False)

        remap = np.full(num_layers, -1, dtype=np.int32)
        for new_idx, old_idx in enumerate(order):
            remap[old_idx] = new_idx
        sorted_labels = np.where(label_map >= 0, remap[np.maximum(label_map, 0)], -1)
        sorted_colors = centroids[order]

        raw_stem = os.path.splitext(os.path.basename(bpy.path.abspath(props.image_path)))[0]
        base_name = _sanitize_name(raw_stem)
        col_name = f"SDF_{base_name}"

        if props.replace_existing and col_name in bpy.data.collections:
            old_col = bpy.data.collections[col_name]
            for obj in list(old_col.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(old_col)

        col = bpy.data.collections.new(col_name)
        col["png2sdf_base_name"] = base_name
        col["png2sdf_pipeline"] = props.pipeline
        context.scene.collection.children.link(col)

        save_pngs_now = bool(props.output_dir) and props.export_sdf_pngs
        created_objs = []
        n_flat = n_lin = n_cplx = 0

        for idx in range(num_layers):
            own_mask = sorted_labels == idx
            mask = (sorted_labels >= idx) if props.mask_mode == "OVERLAP" else own_mask
            if not np.any(mask):
                continue

            srgb = sorted_colors[idx]
            hex_col = _rgb_to_hex(srgb)
            layer_name = f"{base_name}_layer_{idx:02d}_{hex_col}"
            sdf_name = f"{layer_name}_sdf"

            # Detect gradient type strictly on this layer's own unoccluded pixels
            filled_rgb = None
            plane_coef = None
            in_gamut = False
            qt_info = None
            paint_mode = "FLAT"

            if props.gradient_mode == "OFF":
                color_kind = "FLAT"
            else:
                detect_tol = 0.0 if props.gradient_mode == "FORCE_PAINT" else props.gradient_detect_tol
                color_kind, plane_coef, in_gamut = _classify_and_fit_layer(
                    orig_rgb, own_mask, srgb, detect_tol, props.gradient_fit_tol
                )
                if color_kind != "FLAT":
                    filled_rgb = _build_pull_push_color_field(orig_rgb, own_mask)
                if color_kind == "COMPLEX":
                    qt_info = _adaptive_quadtree_leaves(
                        orig_rgb, own_mask, filled_rgb, props.gradient_fit_tol, props.gradient_max_depth
                    )

            if color_kind == "FLAT":
                n_flat += 1
            elif color_kind == "LINEAR":
                n_lin += 1
            else:
                n_cplx += 1

            need_sdf_tex = (
                props.pipeline == "SDF_QUAD" or props.contour_sdf_mode in ("SAVE_ONLY", "BUMP")
            )
            sdf_img = None
            if need_sdf_tex:
                sdf_tex = _compute_sdf(mask, props.sdf_spread)
                sdf_img = _create_sdf_image(
                    name=sdf_name,
                    sdf=sdf_tex,
                    output_dir=props.output_dir,
                    save_png=save_pngs_now,
                    pack=True,
                    alpha_channel_mode=False,
                )

            if props.pipeline == "SDF_QUAD":
                if color_kind == "FLAT":
                    mesh = _build_simple_quad_mesh(layer_name, world_w, world_h)
                    paint_mode = "FLAT"
                elif color_kind == "LINEAR" and in_gamut:
                    # 2 triangles interpolate a linear plane with zero error
                    mesh = _build_simple_quad_mesh(layer_name, world_w, world_h)
                    paint_mode = "LINEAR_PLANE"
                else:
                    if qt_info is None:
                        qt_info = _adaptive_quadtree_leaves(
                            orig_rgb, own_mask, filled_rgb, props.gradient_fit_tol, props.gradient_max_depth
                        )
                    mesh = _quadtree_to_crackfree_mesh(layer_name, world_w, world_h, qt_info[0], qt_info[1])
                    paint_mode = "FIELD"

                _paint_mesh_vertex_colors(mesh, paint_mode, srgb, filled_rgb=filled_rgb, plane_coef=plane_coef)
                mat = _build_sdf_quad_material(
                    f"{layer_name}_mat", sdf_img, srgb, props.sdf_threshold, props.sdf_softness
                )
                z_pos = idx * props.z_separation
            else:
                mask_pad = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
                sdf_pad = _compute_sdf(mask_pad, props.sdf_spread)
                loops = _marching_squares_loops(sdf_pad, level=0.5)
                mesh = _build_contour_mesh(
                    name=layer_name,
                    loops_px=loops,
                    img_w=w,
                    img_h=h,
                    world_w=world_w,
                    world_h=world_h,
                    extrude_depth=props.extrude_depth,
                    smooth_iters=props.contour_smooth_iters,
                    simplify_epsilon=props.simplify_epsilon,
                    min_loop_area=props.min_loop_area,
                    sdf_pad=sdf_pad,
                    sdf_spread=props.sdf_spread,
                    qt_info=qt_info if color_kind == "COMPLEX" else None,
                )
                if mesh is None:
                    continue

                paint_mode = "FLAT" if color_kind == "FLAT" else "FIELD"
                _paint_mesh_vertex_colors(mesh, paint_mode, srgb, filled_rgb=filled_rgb, plane_coef=plane_coef)
                mat = _build_contour_material(
                    f"{layer_name}_mat",
                    srgb,
                    sdf_img=sdf_img,
                    sdf_mode=props.contour_sdf_mode,
                    bump_strength=props.bump_strength,
                    bump_distance=props.bump_distance,
                )
                z_pos = idx * (props.extrude_depth + props.z_separation)

            mesh.materials.append(mat)
            obj = bpy.data.objects.new(layer_name, mesh)
            obj.location = (0.0, 0.0, z_pos)
            obj["png2sdf_role"] = "layer"
            obj["png2sdf_index"] = idx
            obj["png2sdf_hex"] = hex_col
            obj["png2sdf_pipeline"] = props.pipeline
            obj["png2sdf_color_kind"] = color_kind
            obj["png2sdf_sdf_image"] = sdf_img.name if sdf_img else ""
            obj["png2sdf_base_name"] = base_name
            col.objects.link(obj)
            created_objs.append(obj)

        props.last_collection = col
        props.status_text = (
            f"{len(created_objs)} layers ({n_flat} flat, {n_lin} lin, {n_cplx} cplx) | {w}x{h}"
        )

        if props.auto_export and created_objs:
            try:
                count = _run_export(context, props, created_objs)
                props.status_text += f" | Exported {count}"
            except Exception as exc:
                self.report({"WARNING"}, f"Generated layers, but export failed: {exc}")
                return {"FINISHED"}

        self.report({"INFO"}, f"Generated {props.status_text}")
        return {"FINISHED"}


class PNG2SDF_OT_export(bpy.types.Operator):
    bl_idname = "png2sdf.export"
    bl_label = "Export Layers"
    bl_options = {"REGISTER"}

    def execute(self, context):
        props = context.scene.png2sdf_props
        layer_objs = _find_layer_objects(context)
        if not layer_objs:
            self.report({"ERROR"}, "No generated SDF layer objects found to export.")
            return {"CANCELLED"}
        try:
            count = _run_export(context, props, layer_objs)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        props.status_text = f"Exported {count} file(s) from {len(layer_objs)} layers."
        self.report({"INFO"}, props.status_text)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Sidebar Panel UI
# ---------------------------------------------------------------------------

class PNG2SDF_PT_panel(bpy.types.Panel):
    bl_label = "PNG to SDF Layers"
    bl_idname = "PNG2SDF_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PNG to SDF"

    def draw(self, context):
        layout = self.layout
        props = context.scene.png2sdf_props

        box = layout.box()
        box.label(text="1. Input & Color Reduction", icon="IMAGE_DATA")
        box.prop(props, "image_path", text="")
        row = box.row(align=True)
        row.prop(props, "process_max_size")
        row.prop(props, "alpha_threshold")
        box.prop(props, "quantize_mode")
        if props.quantize_mode == "FIXED":
            box.prop(props, "num_colors")
        else:
            box.prop(props, "color_tolerance")
            box.prop(props, "max_colors")
        box.prop(props, "min_area_pct")

        # Gradient Vertex Color Settings
        box = layout.box()
        box.label(text="2. Gradient Vertex Colors", icon="COLOR")
        box.prop(props, "gradient_mode")
        if props.gradient_mode != "OFF":
            box.prop(props, "merge_gradient_bands")
            if props.merge_gradient_bands:
                box.prop(props, "gradient_edge_tol")
            if props.gradient_mode == "AUTO":
                box.prop(props, "gradient_detect_tol")
            row = box.row(align=True)
            row.prop(props, "gradient_fit_tol")
            row.prop(props, "gradient_max_depth")

        box = layout.box()
        box.label(text="3. Pipeline & Layer Stack", icon="MOD_SOLIDIFY")
        box.prop(props, "pipeline")
        box.prop(props, "mask_mode")
        box.prop(props, "stack_order")
        row = box.row(align=True)
        row.prop(props, "world_width")
        row.prop(props, "z_separation")
        box.prop(props, "sdf_spread")

        if props.pipeline == "SDF_QUAD":
            sub = box.box()
            sub.label(text="SDF Quad Shader Settings", icon="SHADING_TEXTURE")
            sub.prop(props, "sdf_threshold")
            sub.prop(props, "sdf_softness")
        else:
            sub = box.box()
            sub.label(text="Contour Mesh Settings", icon="MESH_DATA")
            sub.prop(props, "extrude_depth")
            row = sub.row(align=True)
            row.prop(props, "contour_smooth_iters")
            row.prop(props, "simplify_epsilon")
            sub.prop(props, "min_loop_area")
            sub.prop(props, "contour_sdf_mode")
            if props.contour_sdf_mode == "BUMP":
                row = sub.row(align=True)
                row.prop(props, "bump_strength")
                row.prop(props, "bump_distance")

        box = layout.box()
        row = box.row(align=True)
        row.prop(props, "replace_existing")
        row.prop(props, "auto_export")
        col = box.column()
        col.scale_y = 1.4
        col.operator("png2sdf.generate", icon="PLAY")
        box.label(text=props.status_text, icon="INFO")

        box = layout.box()
        box.label(text="4. Export", icon="EXPORT")
        box.prop(props, "output_dir", text="")
        box.prop(props, "export_format")
        box.prop(props, "export_individual")
        if props.export_individual:
            row = box.row()
            row.separator(factor=1.5)
            row.prop(props, "center_individual_z")
        box.prop(props, "export_combined")
        box.prop(props, "export_sdf_pngs")
        if props.export_format in ("GLB", "GLTF_SEPARATE"):
            box.prop(props, "gltf_embed_sdf_texture")
        col = box.column()
        col.scale_y = 1.25
        col.operator("png2sdf.export", icon="FILE_TICK")


classes = (
    PNG2SDFProperties,
    PNG2SDF_OT_generate,
    PNG2SDF_OT_export,
    PNG2SDF_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.png2sdf_props = bpy.props.PointerProperty(type=PNG2SDFProperties)


def unregister():
    if hasattr(bpy.types.Scene, "png2sdf_props"):
        del bpy.types.Scene.png2sdf_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()