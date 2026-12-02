# SAGE/ui/cluster_propagate.py
# Contributed by Blade Vision Systems, LLC.
"""
Cluster-driven prompt derivation for SAM2 propagation.

Colour clustering is NOT a segmenter here. It is a prompt generator. It never
has to be right about where water ends -- it only has to place prompts in
sensible regions and keep out of ambiguous ones. SAM2 resolves the boundary.

What this produces, per frame:

"Water" below is shorthand for "inside the confirmed mask". Nothing here is
tied to a label name or a label colour -- the target class is whatever mask is
handed in, so this works for any label class.

  positives  one point per connected component of the water clusters, so each
             braided channel gets its own prompt. This is the fix for the
             centroid-on-bar failure: a single centroid of a multi-channel mask
             can land on an exposed bar, while per-component points cannot.

  negatives  points on non-water clusters that touch or are enclosed by water
             components -- the bars *between* channels. These are the direct
             antidote to SAM2 bridging across a bar and merging two channels.
             Distant vegetation and sky are deliberately skipped: SAM2 was
             never going to mask them, so a negative there buys nothing and
             costs prompt budget.

  culling    a propagated positive that now lands in a non-water cluster is
             dropped. Prompt curation, not mask logic.

Ambiguous clusters (those straddling the mask edge -- typically wet sediment)
are assigned to neither side and simply left unprompted, so SAM2 decides.
"""
import numpy as np

# OpenCV is optional. It is imported lazily inside connected_components so
# that importing this module never loads the OpenCV native libraries -- on
# Windows, cv2 and torch ship separate OpenMP runtimes, and loading both into
# one process can abort it outright (exit 0xC0000409) with no Python
# traceback. Deferring the import keeps that risk to the call that needs it,
# and USE_CV2_LABELLER=0 disables it entirely.
import os as _os
_CV2_OK = _os.environ.get("SAGE_USE_CV2_LABELLER", "1") != "0"
_cv2 = None


def _get_cv2():
    global _cv2, _CV2_OK
    if not _CV2_OK:
        return None
    if _cv2 is None:
        try:
            import cv2 as _c
            _cv2 = _c
        except Exception:
            _CV2_OK = False
            return None
    return _cv2

# A cluster counts as water if this much of it falls inside the confident core.
WATER_SHARE_MIN = 0.65
# ...and as definitely-not-water below this. Between the two is ambiguous.
NONWATER_SHARE_MAX = 0.20
# Components smaller than this fraction of the frame get no positive.
MIN_COMPONENT_FRAC = 0.0015
# Every threshold above is a FRACTION OF THE FRAME, which silently assumes a
# large target. A staff gauge occupies well under 1% of the image, so a floor
# of 0.15% of frame can exceed the entire target and reject it as speckle.
# scale_for_target() rescales the size-dependent thresholds against the
# target's own area instead, so a thin post is judged on its own terms.
SMALL_TARGET_FRAC = 0.05        # below this share of frame, rescale
MIN_COMPONENT_OF_TARGET = 0.02  # a component must be this much of the target
# How much of a candidate bar's perimeter must border water before it counts
# as "between channels" rather than "the bank". A mid-channel bar is ringed by
# water; a bank has water on one side only. Adjacency alone cannot tell them
# apart, so enclosure is the discriminator.
#
# Banks are INCLUDED by default: on these frames the bank is where the mask
# actually leaks, so a negative there earns its place. Enclosure still drives
# ordering, so mid-channel bars are prompted first when the budget is tight.
ENCLOSURE_MIN = 0.55
# If the target clusters cover more than this much of the frame, the
# classification has collapsed: everything looks like target, so there are no
# negatives left to constrain SAM2 and the next mask will be worse. Better to
# stop and say so than to feed a degenerate prompt set forward.
DEGENERATE_COVER_MAX = 0.85
# Same idea from the other side: a mask this large was already wrong.
MASK_COVER_MAX = 0.90
# A component of a target cluster must overlap the previous frame's mask by
# at least this fraction to earn a positive. Between consecutive frames the
# target barely moves, so a component with no overlap is not the target -- it
# is something else that happens to share a cluster. This is what stops a
# teal sky that merged with blue water at low K from receiving a positive.
MIN_COMPONENT_OVERLAP = 0.20
# One point per region is too sparse for SAM2 on a large braided reach. Point
# count scales with region area so a big channel gets several well-separated
# prompts while a thin side channel still gets one.
POINTS_PER_REGION_MAX = 8
AREA_PER_POINT = 0.010          # one point per ~1% of frame area
# Cap on any single background region, so a large sky cannot consume the
# whole negative budget when SAM2 was never going to mask it anyway.
NEG_PER_REGION_MAX = 2
# A negative must not land where the target was last frame. Between frames
# minutes apart the target barely moves, so anything inside the previous mask
# is target regardless of what the colour model says about it. This is what
# stops sun glitter and shading -- which classify as non-target -- from
# collecting negatives in the middle of the water.
NEG_EXCLUDE_OVERLAP = 0.30
# Holes smaller than this fraction of the frame are filled before the target
# border is computed, so speckle inside the target does not manufacture
# hundreds of tiny 'adjacent background' regions.
HOLE_FILL_FRAC = 0.02
# Spatial gate. Sun glare on water is near-white; so is a hazy sky. Once the
# user annotates the glare as water, the model learns a near-white target
# centre -- and that same centre then claims the sky, because the two are the
# same colour. Colour cannot separate them. Position can: water is near where
# water was a few minutes ago, and sky never is. Target pixels must therefore
# fall within this fraction of the frame height of the previous mask.
SEARCH_DILATE_FRAC = 0.06
# Points guaranteed inside the previous mask's eroded core, placed whatever
# the colour model says. Where glare and sky share a colour the model cannot
# commit either way, so those pixels get no positive and SAM2 is left with a
# hole in the middle of the water. These encode 'this was water, it still is'
# directly, which is information the colour model does not have.
ANCHOR_POINTS = 4


# ---------------------------------------------------------------------------
# Colour-space conversions live here (pure numpy) so space selection can run
# without Qt.
# ---------------------------------------------------------------------------
COLOR_SPACES = ("Lab", "HSV (Cartesian)", "RGB")


# ---------------------------------------------------------------------------
# Colour-space conversion
#
# Lab is the default and the one the pipeline is expected to use: perceptually
# uniform, Euclidean-compatible, and it keeps L rather than discarding it.
# Discarding L is the standard advice for lighting invariance, but turbid water
# and wet sediment differ mainly in luminance here, so L carries the signal that
# matters most for the hard case.
# ---------------------------------------------------------------------------
def _srgb_to_lab(rgb):
    """rgb: float array in [0,1], shape (...,3) -> Lab, D65."""
    m = rgb > 0.04045
    lin = np.where(m, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    mat = np.array([[0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
    xyz = lin @ mat.T
    xyz /= np.array([0.95047, 1.00000, 1.08883])
    e, k = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _lab_to_srgb(lab):
    """Inverse of _srgb_to_lab, for rendering cluster centres as swatches."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    e, k = 216.0 / 24389.0, 24389.0 / 27.0
    def finv(t):
        t3 = t ** 3
        return np.where(t3 > e, t3, (116.0 * t - 16.0) / k)
    xyz = np.stack([finv(fx), finv(fy), finv(fz)], axis=-1)
    xyz *= np.array([0.95047, 1.00000, 1.08883])
    mat = np.array([[3.2404542, -1.5371385, -0.4985314],
                    [-0.9692660, 1.8760108, 0.0415560],
                    [0.0556434, -0.2040259, 1.0572252]], dtype=np.float64)
    lin = xyz @ mat.T
    m = lin > 0.0031308
    srgb = np.where(m, 1.055 * np.abs(lin) ** (1 / 2.4) - 0.055, 12.92 * lin)
    return np.clip(srgb, 0.0, 1.0)


def _rgb_to_hsv_cartesian(rgb):
    """HSV with hue unrolled to Cartesian, so K-means doesn't treat 359 deg and
    1 deg as maximally distant. Included for comparison, but expect it to be
    unstable on this imagery: hue is undefined as saturation approaches zero,
    and these frames are dominated by desaturated browns and greys. The
    Cartesian fix addresses wraparound, not that degeneracy."""
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    idx = nz & (mx == r)
    h[idx] = ((g[idx] - b[idx]) / d[idx]) % 6.0
    idx = nz & (mx == g)
    h[idx] = ((b[idx] - r[idx]) / d[idx]) + 2.0
    idx = nz & (mx == b)
    h[idx] = ((r[idx] - g[idx]) / d[idx]) + 4.0
    h *= np.pi / 3.0
    s = np.where(mx > 1e-12, d / np.maximum(mx, 1e-12), 0.0)
    # Scale the chroma plane so it is commensurate with V, which spans [0,1].
    return np.stack([s * np.cos(h), s * np.sin(h), mx], axis=-1)


def to_space(rgb01, space):
    if space.startswith("Lab"):
        return _srgb_to_lab(rgb01)
    if space.startswith("HSV"):
        return _rgb_to_hsv_cartesian(rgb01)
    return rgb01.copy()


def centers_to_rgb(centers, space):
    """Cluster centres -> displayable sRGB, for the swatch bar."""
    if space.startswith("Lab"):
        return _lab_to_srgb(centers)
    if space.startswith("HSV"):
        x, y, v = centers[..., 0], centers[..., 1], centers[..., 2]
        h = np.arctan2(y, x) % (2 * np.pi)
        s = np.clip(np.hypot(x, y), 0.0, 1.0)
        i = np.floor(h / (np.pi / 3.0)) % 6
        f = (h / (np.pi / 3.0)) - np.floor(h / (np.pi / 3.0))
        v = np.clip(v, 0.0, 1.0)
        p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
        out = np.zeros(centers.shape)
        for k, (rr, gg, bb) in enumerate([(v, t, p), (q, v, p), (p, v, t),
                                          (p, q, v), (t, p, v), (v, p, q)]):
            m = i == k
            out[m] = np.stack([rr, gg, bb], axis=-1)[m]
        return np.clip(out, 0.0, 1.0)
    return np.clip(centers, 0.0, 1.0)




# ---------------------------------------------------------------------------
# K-means lives here rather than in the filmstrip module so this file stays
# pure numpy and importable without Qt.
# ---------------------------------------------------------------------------
def kmeans(X, k, init=None, iters=25, seed=0):
    n = X.shape[0]
    k = max(1, min(int(k), n))
    if init is not None and len(init) == k:
        C = np.asarray(init, dtype=np.float64).copy()
    else:
        rs = np.random.RandomState(seed)
        # k-means++ seeding: far better separation than uniform random picks,
        # and cheap at this sample size.
        C = np.empty((k, X.shape[1]))
        C[0] = X[rs.randint(n)]
        d2 = ((X - C[0]) ** 2).sum(1)
        for j in range(1, k):
            total = float(d2.sum())
            if not np.isfinite(total) or total <= 1e-12:
                # Every remaining candidate is identical to a chosen centre
                # (a flat region such as blown-out sky). Weighted sampling is
                # undefined here, so fall back to a uniform pick.
                C[j] = X[rs.randint(n)]
            else:
                probs = d2 / total
                probs = probs / probs.sum()      # guard float drift
                C[j] = X[rs.choice(n, p=probs)]
            d2 = np.minimum(d2, ((X - C[j]) ** 2).sum(1))

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        new = d.argmin(1).astype(np.int32)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                C[j] = X[m].mean(0)
    return labels, C



# ---------------------------------------------------------------------------
# Small connected-component labeller (4-connectivity, union-find).
# Avoids a scipy dependency; the label maps here are ~128px wide.
# ---------------------------------------------------------------------------
def connected_components(mask):
    """Label 4-connected regions. Returns (labels HxW int32, count).

    OpenCV when available: the pure-Python union-find below is ~11x slower on a
    189x256 grid (37 ms vs 3.4 ms), and this runs at least four times per frame,
    so the difference is seconds over a long run rather than milliseconds.
    """
    cv = _get_cv2()
    if cv is not None:
        n, lab = cv.connectedComponents(
            np.ascontiguousarray(mask.astype(np.uint8)), connectivity=4)
        return lab.astype(np.int32), int(n) - 1     # label 0 is background
    return _connected_components_py(mask)


def _connected_components_py(mask):
    """Fallback labeller for environments without OpenCV."""
    h, w = mask.shape
    lab = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            up = lab[y - 1, x] if y > 0 else 0
            lf = lab[y, x - 1] if x > 0 else 0
            if up and lf:
                lab[y, x] = min(up, lf)
                union(up, lf)
            elif up or lf:
                lab[y, x] = up or lf
            else:
                lab[y, x] = nxt
                parent.append(nxt)
                nxt += 1

    remap, out_n = {}, 0
    for y in range(h):
        for x in range(w):
            v = lab[y, x]
            if not v:
                continue
            r = find(v)
            if r not in remap:
                out_n += 1
                remap[r] = out_n
            lab[y, x] = remap[r]
    return lab, out_n


def _erode(mask, iters=2):
    """Shrink a boolean mask so edge pixels don't contaminate cluster scoring."""
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, constant_values=False)
        m = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] &
             p[1:-1, :-2] & p[1:-1, 2:])
    return m


def _dilate(mask, iters=1):
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, constant_values=False)
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] |
             p[1:-1, :-2] | p[1:-1, 2:])
    return m


def _spread_points(component, n):
    """Up to n well-separated interior points of a component.

    Greedy farthest-point selection: take the deepest pixel, then repeatedly
    take the candidate furthest from everything chosen so far. Random sampling
    clumps, and clumped prompts tell SAM2 less than spread ones do.
    """
    if n <= 1:
        p = _interior_point(component)
        return [p] if p else []
    # Erode once so points sit off the rim, but keep the region if erosion
    # would empty it (thin channels).
    inner = _erode(component, 1)
    if not inner.any():
        inner = component
    ys, xs = np.where(inner)
    if len(xs) == 0:
        return []
    # Subsample candidates for speed on large regions.
    if len(xs) > 4000:
        step = len(xs) // 4000
        ys, xs = ys[::step], xs[::step]
    pts = np.stack([xs, ys], 1).astype(np.float64)
    first = _interior_point(component)
    chosen = [np.array(first, dtype=np.float64)] if first else [pts[len(pts) // 2]]
    d = ((pts - chosen[0]) ** 2).sum(1)
    for _ in range(min(n, len(pts)) - 1):
        i = int(d.argmax())
        if d[i] <= 0:
            break
        chosen.append(pts[i])
        d = np.minimum(d, ((pts - pts[i]) ** 2).sum(1))
    return [(int(p[0]), int(p[1])) for p in chosen]


def _n_points_for(area, frame_px, cap, per_point=None):
    """Point budget for a region, scaled by its share of the frame."""
    per_point = AREA_PER_POINT if per_point is None else per_point
    return int(max(1, min(cap, round((area / frame_px) / per_point))))


def _interior_point(component):
    """A point well inside a component, not on its rim. Distance-transform by
    repeated erosion: the last non-empty erosion holds the deepest pixels."""
    cur = component
    for _ in range(12):
        nxt = _erode(cur, 1)
        if not nxt.any():
            break
        cur = nxt
    ys, xs = np.where(cur)
    if len(xs) == 0:
        ys, xs = np.where(component)
    if len(xs) == 0:
        return None
    i = len(xs) // 2
    return int(xs[i]), int(ys[i])


# ---------------------------------------------------------------------------
def classify_clusters(labels, mask_bool, water_min=None, nonwater_max=None):
    """Split cluster IDs into water / non-water / ambiguous by how much of each
    cluster falls inside the confident (eroded) core of the confirmed mask."""
    water_min = WATER_SHARE_MIN if water_min is None else water_min
    nonwater_max = NONWATER_SHARE_MAX if nonwater_max is None else nonwater_max
    core = _erode(mask_bool, 2)
    k = int(labels.max()) + 1
    water, nonwater, ambiguous, shares = [], [], [], {}
    for c in range(k):
        m = labels == c
        n = int(m.sum())
        if n == 0:
            continue
        share = float((m & core).sum()) / n
        shares[c] = share
        if share >= water_min:
            water.append(c)
        elif share <= nonwater_max:
            nonwater.append(c)
        else:
            ambiguous.append(c)
    return water, nonwater, ambiguous, shares


def _enclosure(component, water_mask):
    """Fraction of the component's immediate surroundings that is water."""
    ring = _dilate(component, 2) & ~component
    n = int(ring.sum())
    if n == 0:
        return 0.0
    return float((ring & water_mask).sum()) / n


def derive_prompts(labels, mask_bool, prev_fg=None, prev_bg=None,
                   max_neg=12, scale=(1.0, 1.0), include_banks=True,
                   water_min=None, nonwater_max=None):
    """Derive prompts for the NEXT frame from its cluster map plus the previous
    frame's confirmed mask.

    labels     (h,w) cluster map for the next frame, warm-started so IDs match
    mask_bool  (h,w) confirmed mask from the previous frame, same grid
    prev_fg/bg previously propagated prompts, in label-grid coords, for culling
    scale      (sx, sy) to map label-grid coords back to full image coords

    Returns a dict with fg/bg point lists in FULL IMAGE coords, plus the
    diagnostic breakdown so the UI can explain what it did.
    """
    water, nonwater, ambiguous, shares = classify_clusters(
        labels, mask_bool, water_min=water_min, nonwater_max=nonwater_max)
    sx, sy = scale
    h, w = labels.shape
    frame_px = h * w
    # Smallest component kept, scaled to the target as derive_prompts_supervised
    # does. It was referenced below but never defined (NameError on first use).
    min_comp_frac, _area_per_point = scale_for_target(mask_bool)

    water_mask = np.isin(labels, water) if water else np.zeros_like(labels, bool)

    # --- degeneracy guards ------------------------------------------------
    # These fire before any prompt is placed, so the caller can stop with a
    # diagnosis instead of propagating a collapsed classification forward.
    cover = float(water_mask.sum()) / frame_px
    mask_cover = float(mask_bool.sum()) / frame_px
    degenerate = None
    if mask_cover >= MASK_COVER_MAX:
        degenerate = (f"the incoming mask covers {mask_cover*100:.0f}% of the "
                      f"frame -- it was already wrong, so nothing derived from "
                      f"it can be right")
    elif not nonwater:
        degenerate = (f"every cluster classified as target ({water}); no "
                      f"background left to place negatives on. Raise the "
                      f"inside-mask threshold or increase K")
    elif cover >= DEGENERATE_COVER_MAX:
        degenerate = (f"target clusters cover {cover*100:.0f}% of the frame; "
                      f"classification has collapsed. Raise the inside-mask "
                      f"threshold or increase K")

    # --- positives: one per water component ------------------------------
    fg = []
    comp, n = connected_components(water_mask)
    kept_components = 0
    rejected_components = []
    for i in range(1, n + 1):
        c = comp == i
        csize = int(c.sum())
        if csize < min_comp_frac * frame_px:
            continue
        # Continuity gate: does this component correspond to where the target
        # actually was? A cluster can span unrelated regions when two scene
        # elements share a colour; overlap with the previous mask separates
        # them without needing the clustering to be right.
        overlap = float((c & mask_bool).sum()) / csize
        if overlap < MIN_COMPONENT_OVERLAP:
            rejected_components.append((csize, round(overlap, 3)))
            continue
        p = _interior_point(c & mask_bool if (c & mask_bool).any() else c)
        if p is not None:
            fg.append((int(p[0] * sx), int(p[1] * sy)))
            kept_components += 1

    # --- negatives: non-water clusters adjacent to / enclosed by water ----
    # A bar between two channels touches water on both sides; distant
    # vegetation does not. Adjacency is the filter that separates them.
    near_water = _dilate(water_mask, 3) & ~water_mask
    bg = []
    banks_skipped = []
    if nonwater:
        cand = np.isin(labels, nonwater) & near_water
        ccomp, cn = connected_components(cand)
        sized = []
        for i in range(1, cn + 1):
            c = ccomp == i
            s = int(c.sum())
            if s < min_comp_frac * frame_px:
                continue
            enc = _enclosure(c, water_mask)
            if not include_banks and enc < ENCLOSURE_MIN:
                banks_skipped.append(i)
                continue
            sized.append((enc, s, i))
        # Most-enclosed first: a bar ringed by water is exactly what SAM2
        # bridges across, and is worth a negative more than a bank is.
        sized.sort(reverse=True)
        for _e, _s, i in sized[:max_neg]:
            p = _interior_point(ccomp == i)
            if p is not None:
                bg.append((int(p[0] * sx), int(p[1] * sy)))

    # --- cull propagated prompts that no longer sit in a sensible cluster --
    culled_fg = culled_bg = 0
    if prev_fg:
        for (x, y) in prev_fg:
            gx, gy = int(x / sx), int(y / sy)
            if 0 <= gx < w and 0 <= gy < h:
                if labels[gy, gx] in water:
                    fg.append((int(x), int(y)))
                else:
                    culled_fg += 1
    if prev_bg:
        for (x, y) in prev_bg:
            gx, gy = int(x / sx), int(y / sy)
            if 0 <= gx < w and 0 <= gy < h:
                if labels[gy, gx] in nonwater:
                    bg.append((int(x), int(y)))
                else:
                    culled_bg += 1

    # de-duplicate while preserving order
    def uniq(pts):
        seen, out = set(), []
        for p in pts:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    return {
        "fg": uniq(fg),
        "bg": uniq(bg),
        "water_clusters": water,
        "nonwater_clusters": nonwater,
        "ambiguous_clusters": ambiguous,
        "shares": shares,
        "components": kept_components,
        "culled_fg": culled_fg,
        "culled_bg": culled_bg,
        "banks_skipped": len(banks_skipped),
        "cover": cover,
        "mask_cover": mask_cover,
        "degenerate": degenerate,
        "rejected_components": rejected_components,
    }


def summarize(d):
    """One-line human summary for the status bar / log."""
    if d.get("degenerate"):
        return f"STOPPED: {d['degenerate']}"
    if not d.get("shares"):          # supervised path
        return (f"{len(d['fg'])} positives across {d['components']} target "
                f"region(s), {len(d['bg'])} negatives; model covers "
                f"{d.get('cover', 0)*100:.2f}% of frame "
                f"(culled {d['culled_fg']} fg / {d['culled_bg']} bg, "
                f"{len(d.get('rejected_components', []))} region(s) rejected "
                f"for no overlap, {d.get('speckle_removed', 0)} speckle px)")
    return (f"{len(d['fg'])} positives across {d['components']} water "
            f"component(s), {len(d['bg'])} negatives on adjacent bars; "
            f"clusters water={d['water_clusters']} "
            f"nonwater={d['nonwater_clusters']} "
            f"ambiguous={d['ambiguous_clusters']} "
            f"(culled {d['culled_fg']} fg / {d['culled_bg']} bg, "
            f"{d.get('banks_skipped', 0)} bank region(s) skipped, "
            f"{len(d.get('rejected_components', []))} component(s) rejected "
            f"for no overlap with the previous mask)")


# ---------------------------------------------------------------------------
# Supervised colour model
#
# The earlier approach clustered the whole frame and then asked which clusters
# fell inside the mask. That fails whenever two scene elements share a colour
# cluster: a teal sky and blue water merge at low K, the merged cluster scores
# as target because water outnumbers sky, and sky pixels inherit the label.
# No threshold recovers from it -- the cluster is one unit.
#
# The mask already says exactly which pixels are target. So fit centres on the
# in-mask pixels and separately on the out-mask pixels, and classify the next
# frame by which set a pixel is closer to. Sky is then compared against sky
# centres learned from outside the mask, not lumped in with water.
# ---------------------------------------------------------------------------
def build_color_model(space_pixels, mask_bool, k_in=4, k_out=6):
    """space_pixels: (h,w,3) already converted to the working colour space.
    Returns (centers_in, centers_out) or None if either side is empty."""
    flat = space_pixels.reshape(-1, space_pixels.shape[-1])
    m = mask_bool.reshape(-1)
    inside, outside = flat[m], flat[~m]
    if len(inside) < k_in or len(outside) < k_out:
        return None
    _, c_in = kmeans(inside, k_in, seed=1)
    _, c_out = kmeans(outside, k_out, seed=2)
    return c_in, c_out


def classify_by_model(space_pixels, model):
    """Label every pixel target / not-target by nearest learned centre.
    Returns (target_bool (h,w), labels (h,w)) where labels index the combined
    centre set, so downstream code can still reason about which centre won."""
    c_in, c_out = model
    h, w = space_pixels.shape[:2]
    X = space_pixels.reshape(-1, space_pixels.shape[-1])
    C = np.vstack([c_in, c_out])
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
    nearest = d.argmin(1)
    target = nearest < len(c_in)
    return target.reshape(h, w), nearest.reshape(h, w).astype(np.int32)


def scale_for_target(prev_mask):
    """Size-dependent thresholds scaled to the target actually being tracked.

    Returns (min_component_frac, area_per_point). For a large target these are
    the module defaults; for a small one both shrink in proportion, so a staff
    gauge is not discarded by a floor meant for a river and still receives
    several prompts rather than one.
    """
    frac = float(prev_mask.mean()) if prev_mask.size else 0.0
    if frac <= 0.0:
        return MIN_COMPONENT_FRAC, AREA_PER_POINT
    if frac >= SMALL_TARGET_FRAC:
        return MIN_COMPONENT_FRAC, AREA_PER_POINT
    # Judge components against the target, not the frame, with a hard floor so
    # single stray pixels are still rejected.
    min_comp = max(frac * MIN_COMPONENT_OF_TARGET, 1e-5)
    # One point per ~1/8 of the target, so a small target gets a real budget.
    per_point = max(frac / 8.0, 1e-5)
    return min_comp, per_point


def derive_prompts_supervised(space_pixels, model, prev_mask,
                              prev_fg=None, prev_bg=None, max_neg=12,
                              scale=(1.0, 1.0), include_banks=True,
                              search_dilate=None, anchor_points=None):
    """Prompt derivation on top of the supervised classification.

    Keeps the parts that were working -- one positive per target component,
    negatives on non-target regions bordering the target, continuity gating
    against the previous mask -- but the target map now comes from a model
    fitted to the user's own annotation rather than from unsupervised clusters.
    """
    target, labels = classify_by_model(space_pixels, model)
    sx, sy = scale
    h, w = target.shape
    frame_px = h * w

    # Spatial gate before anything else. Keeps glare-coloured water (which
    # sits on the old mask) and drops glare-coloured sky (which does not).
    # Disable by passing search_dilate=0 to see the raw colour classification.
    if anchor_points is None:
        anchor_points = ANCHOR_POINTS
    min_comp_frac, area_per_point = scale_for_target(prev_mask)
    colour_only = target.copy()
    if search_dilate is None:
        search_dilate = max(1, int(round(SEARCH_DILATE_FRAC * h)))
    if search_dilate > 0:
        allowed = _dilate(prev_mask, int(search_dilate))
        target = target & allowed
    spatial_rejected = int(colour_only.sum() - target.sum())

    # Drop speckle before anything else. A handful of misclassified pixels in
    # the sky are harmless in themselves, but each one becomes a target
    # component with its own border ring, and those rings then soak up the
    # negative budget on sky that SAM2 was never going to mask.
    tcomp, tn = connected_components(target)
    clean = np.zeros_like(target)
    for i in range(1, tn + 1):
        c = tcomp == i
        if c.sum() >= min_comp_frac * frame_px:
            clean |= c
    speckle_removed = int(target.sum() - clean.sum())
    target = clean

    # Fill small holes. Glitter and shading punch holes in the target; each
    # hole would otherwise present a border ring and collect negatives in the
    # middle of the water.
    holes, hn = connected_components(~target)
    filled = 0
    for i in range(1, hn + 1):
        hcomp = holes == i
        # A hole touching the frame edge is background, not an interior hole.
        touches_edge = (hcomp[0].any() or hcomp[-1].any()
                        or hcomp[:, 0].any() or hcomp[:, -1].any())
        if touches_edge:
            continue
        if hcomp.sum() <= HOLE_FILL_FRAC * frame_px:
            target = target | hcomp
            filled += int(hcomp.sum())

    fg, rejected = [], []
    comp, n = connected_components(target)
    kept = 0
    for i in range(1, n + 1):
        c = comp == i
        csize = int(c.sum())
        if csize < min_comp_frac * frame_px:
            continue
        overlap = float((c & prev_mask).sum()) / csize
        if overlap < MIN_COMPONENT_OVERLAP:
            rejected.append((csize, round(overlap, 3)))
            continue
        core = c & prev_mask
        src = core if core.any() else c
        n_pts = _n_points_for(csize, frame_px, POINTS_PER_REGION_MAX, area_per_point)
        for p in _spread_points(src, n_pts):
            fg.append((int(p[0] * sx), int(p[1] * sy)))
        kept += 1

    # Border ring of the cleaned target only.
    # Anchor positives: sampled from the old mask core by position alone, so
    # ambiguous regions (glare) are still prompted.
    anchors = []
    if anchor_points > 0:
        core = _erode(prev_mask, 3)
        if core.any():
            for p in _spread_points(core, anchor_points):
                anchors.append((int(p[0] * sx), int(p[1] * sy)))
            fg.extend(anchors)

    near = _dilate(target, 3) & ~target
    bg = []
    banks = 0
    ccomp, cn = connected_components(near)
    sized = []
    for i in range(1, cn + 1):
        c = ccomp == i
        s = int(c.sum())
        if s < min_comp_frac * frame_px:
            continue
        # Refuse any candidate sitting largely where the target was last
        # frame -- that is target the model failed on, not background.
        if float((c & prev_mask).sum()) / s > NEG_EXCLUDE_OVERLAP:
            continue
        enc = _enclosure(c, target)
        if not include_banks and enc < ENCLOSURE_MIN:
            banks += 1
            continue
        sized.append((enc, s, i))
    sized.sort(reverse=True)
    # Enclosure-ranked: bars ringed by target first, banks next, distant
    # background last. Each region is capped so one large area cannot eat the
    # whole budget.
    for _e, s, i in sized:
        if len(bg) >= max_neg:
            break
        n_pts = min(NEG_PER_REGION_MAX,
                    _n_points_for(s, frame_px, NEG_PER_REGION_MAX, area_per_point),
                    max_neg - len(bg))
        for p in _spread_points((ccomp == i) & ~prev_mask, n_pts):
            # Belt and braces: never emit a negative inside the old mask.
            if not prev_mask[min(p[1], h - 1), min(p[0], w - 1)]:
                bg.append((int(p[0] * sx), int(p[1] * sy)))

    culled_fg = culled_bg = 0
    for pts, keep, out in ((prev_fg or [], True, fg), (prev_bg or [], False, bg)):
        for (x, y) in pts:
            gx, gy = int(x / sx), int(y / sy)
            if 0 <= gx < w and 0 <= gy < h:
                if bool(target[gy, gx]) == keep:
                    out.append((int(x), int(y)))
                elif keep:
                    culled_fg += 1
                else:
                    culled_bg += 1

    def uniq(pts):
        seen, o = set(), []
        for p in pts:
            if p not in seen:
                seen.add(p); o.append(p)
        return o

    cover = float(target.sum()) / frame_px
    degenerate = None
    if cover >= DEGENERATE_COVER_MAX:
        degenerate = (f"the colour model labels {cover*100:.0f}% of the frame "
                      f"as target; it cannot discriminate here")
    elif cover <= 0.001:
        degenerate = "the colour model labels almost nothing as target"

    return {
        "fg": uniq(fg), "bg": uniq(bg),
        "components": kept, "rejected_components": rejected,
        "culled_fg": culled_fg, "culled_bg": culled_bg,
        "banks_skipped": banks, "cover": cover,
        "speckle_removed": speckle_removed,
        "spatial_rejected": spatial_rejected,
        "target_frac": float(prev_mask.mean()) if prev_mask.size else 0.0,
        "min_component_frac": min_comp_frac,
        "anchors": len(anchors),
        "holes_filled": filled,
        "mask_cover": float(prev_mask.sum()) / frame_px,
        "degenerate": degenerate,
        "water_clusters": [], "nonwater_clusters": [], "ambiguous_clusters": [],
        "shares": {},
    }


# ---------------------------------------------------------------------------
# Automatic colour-space selection
#
# Which space separates target from background is a property of the imagery,
# not something to be settled by argument. The annotated mask is ground truth,
# so each candidate can be scored directly: fit the model, classify the same
# frame, and measure agreement with the mask.
#
# Standardisation is a candidate in its own right. Lab's channels have very
# different spreads (L spans 0-100, a and b roughly +/-100), so Euclidean
# distance weights them unequally by accident. HSV-Cartesian happens to be
# commensurate. Dividing each channel by its standard deviation removes that
# accident and lets the spaces be compared on their merits.
# ---------------------------------------------------------------------------
def standardize(X):
    """Zero-mean, unit-variance per channel."""
    mu = X.reshape(-1, X.shape[-1]).mean(0)
    sd = X.reshape(-1, X.shape[-1]).std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (X - mu) / sd


def score_space(rgb01, mask_bool, space, standardized, k_in=4, k_out=6):
    """Dice between the model's classification and the annotation.

    Measured on the annotated frame itself, so it is a fit score rather than a
    generalisation estimate. With only k_in + k_out centres the model has far
    too little capacity to memorise a mask, so a high score means the space
    genuinely separates the two classes rather than that it overfitted.
    """
    X = to_space(rgb01, space)
    if standardized:
        X = standardize(X)
    model = build_color_model(X, mask_bool, k_in=k_in, k_out=k_out)
    if model is None:
        return None
    pred, _ = classify_by_model(X, model)
    inter = float((pred & mask_bool).sum())
    denom = float(pred.sum() + mask_bool.sum())
    dice = (2.0 * inter / denom) if denom else 0.0

    # Class separation in standard-deviation units, reported alongside so a
    # marginal Dice win can be sanity-checked against the underlying geometry.
    f = X.reshape(-1, X.shape[-1])
    m = mask_bool.reshape(-1)
    if m.any() and (~m).any():
        sd = f.std(0) + 1e-9
        sep = float(np.linalg.norm(np.abs(f[m].mean(0) - f[~m].mean(0)) / sd))
    else:
        sep = 0.0
    return {"space": space, "standardized": standardized,
            "dice": dice, "separation": sep, "model": model}


def select_color_space(rgb01, mask_bool, spaces=None, k_in=4, k_out=6):
    """Score every space x standardisation combination and return the best.

    Returns (best, ranked_list). `best` carries the already-fitted model, so
    the winning combination costs nothing extra to use.
    """
    spaces = spaces or list(COLOR_SPACES)
    results = []
    for sp in spaces:
        for std in (False, True):
            r = score_space(rgb01, mask_bool, sp, std, k_in, k_out)
            if r is not None:
                results.append(r)
    if not results:
        return None, []
    # Dice saturates on easy frames, where several spaces reproduce the mask
    # perfectly and the ranking becomes arbitrary. Break ties on class
    # separation: among combinations that fit equally well, prefer the one
    # whose classes sit furthest apart, since that is the one most likely to
    # hold up on the next frame rather than only on this one.
    results.sort(key=lambda r: (-round(r["dice"], 3), -r["separation"]))
    return results[0], results


def describe_ranking(results, top=None):
    """Human-readable table of the comparison."""
    lines = ["  space                  std    Dice   separation"]
    for r in results[:top or len(results)]:
        lines.append(f"  {r['space']:<22} {'yes' if r['standardized'] else ' no'}   "
                     f"{r['dice']:.3f}   {r['separation']:.2f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Texture features
#
# Colour alone cannot separate turbid water from wet sediment: they occupy
# nearly the same place in every colour space. What separates them is surface
# structure -- water is smooth, sediment is granular -- which is exactly the
# information a gradient operator computes and a Canny edge map then discards
# by thresholding to binary at a single scale.
#
# So keep the gradient rather than binarise it, at more than one scale, and
# append it to the colour vector as evidence. The supervised model then learns
# "target pixels are smooth, background is textured" from the user's own
# annotation instead of anyone tuning thresholds by hand.
# ---------------------------------------------------------------------------
def _box_blur(a, r):
    """Separable box blur via summed-area table. Cheap and dependency-free."""
    if r < 1:
        return a.copy()
    pad = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = a.shape
    k = 2 * r + 1
    out = (c[k:k + h, k:k + w] - c[0:h, k:k + w]
           - c[k:k + h, 0:w] + c[0:h, 0:w])
    return out / float(k * k)


def texture_features(gray, scales=(1, 3)):
    """(h, w, 2*len(scales)) stack of gradient magnitude and local variance.

    gray: float array in [0,1].

    Gradient magnitude carries "is there structure here"; local variance
    carries "how granular is it". They are correlated but not redundant -- a
    smooth ramp has gradient without variance, and fine speckle has variance
    with little coherent gradient.
    """
    feats = []
    for r in scales:
        sm = _box_blur(gray, r)
        gy, gx = np.gradient(sm)
        feats.append(np.hypot(gx, gy))
        mean = _box_blur(gray, r + 1)
        var = np.maximum(_box_blur(gray * gray, r + 1) - mean * mean, 0.0)
        feats.append(np.sqrt(var))
    return np.stack(feats, axis=-1)


def build_features(rgb01, space, use_texture=True, scales=(1, 3),
                   texture_weight=1.0):
    """Per-pixel feature vector: colour, optionally plus texture.

    Every channel is standardised before the texture channels are appended.
    Without that the comparison is meaningless -- Lab's L spans 0-100 while a
    gradient magnitude spans about 0-0.2, so raw Euclidean distance would
    ignore texture entirely.

    texture_weight scales the texture block after standardisation, so its
    influence relative to colour is explicit rather than an accident of units.
    """
    colour = standardize(to_space(rgb01, space))
    if not use_texture:
        return colour
    gray = rgb01[..., :3].mean(axis=-1)
    tex = standardize(texture_features(gray, scales)) * float(texture_weight)
    return np.concatenate([colour, tex], axis=-1)
