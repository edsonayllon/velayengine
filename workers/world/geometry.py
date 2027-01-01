"""The geometry of a generated world: panoramas, the depth behind them, and the walk through them.

Everything here is OpenCV's way round (x right, y down, z forward) in metres, with the world's
origin at the eye of the first panorama. A panorama is a 2:1 equirectangular picture whose middle
looks along +z, as Matrix-3D's video model expects. `formats.py` turns the result Y-up for the
engine. Pure PyTorch, so it runs the same on a CPU (the tests) and on the worker's GPU.
"""

import math

import torch
import torch.nn.functional as F


def directions(height, width, device="cpu"):
    """The unit direction through each pixel of an equirectangular picture: [H, W, 3]."""
    lon = ((torch.arange(width, device=device) + 0.5) / width - 0.5) * 2 * math.pi
    lat = ((torch.arange(height, device=device) + 0.5) / height - 0.5) * math.pi
    lat, lon = torch.meshgrid(lat, lon, indexing="ij")
    return torch.stack([lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()], -1)


def to_uv(d):
    """Where directions fall on a panorama, as fractions of its width and height."""
    lon = torch.atan2(d[..., 0], d[..., 2])
    lat = torch.atan2(d[..., 1], d[..., [0, 2]].norm(dim=-1))
    return lon / (2 * math.pi) + 0.5, lat / math.pi + 0.5


def sample(pano, d, mode="bilinear"):
    """A panorama [H, W, C] seen along directions [..., 3], wrapping round at its edges."""
    h, w = pano.shape[:2]
    u, v = to_uv(d)
    pad = 2
    img = pano.permute(2, 0, 1)[None]
    img = torch.cat([img[..., -pad:], img, img[..., :pad]], -1)
    x = (u * w + pad) / (w + 2 * pad) * 2 - 1
    y = v * 2 - 1
    grid = torch.stack([x, y], -1).reshape(1, -1, 1, 2)
    out = F.grid_sample(img, grid, mode=mode, padding_mode="border", align_corners=False)
    return out[0, :, :, 0].T.reshape(*d.shape[:-1], pano.shape[2])


def look(yaw, pitch, device="cpu"):
    """A camera's axes in the world (columns right, down, forward); pitch is up, both in degrees."""
    a, b = math.radians(yaw), math.radians(pitch)
    fwd = [math.sin(a) * math.cos(b), -math.sin(b), math.cos(a) * math.cos(b)]
    right = [math.cos(a), 0.0, -math.sin(a)]
    down = [math.sin(a) * math.sin(b), math.cos(b), math.cos(a) * math.sin(b)]
    return torch.tensor([right, down, fwd], device=device, dtype=torch.float32).T


def rays(size, fov, device="cpu"):
    """A square camera's rays with z = 1, [size, size, 3], and its focal length in pixels."""
    f = size / 2 / math.tan(math.radians(fov) / 2)
    c = (torch.arange(size, device=device) + 0.5 - size / 2) / f
    y, x = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([x, y, torch.ones_like(x)], -1), f


# Views that cover the sphere with overlaps, for a depth model that wants ordinary photos.
VIEWS = (
    [(yaw, 0) for yaw in range(0, 360, 60)]
    + [(yaw, 50) for yaw in range(30, 390, 90)]
    + [(yaw, -50) for yaw in range(30, 390, 90)]
    + [(0, 90), (0, -90)]
)


def merge_views(depths, skies, fov, height, width):
    """One panorama of distance from per-view depth maps.

    `depths` and `skies` are [N, S, S], one per entry of `VIEWS`: metres along the view's axis,
    and how sure the model is of sky (0..1). Each view is off by its own factor, so the factors
    are solved for together on the overlaps, and the views are then blended toward their middles.
    Returns distance from the eye [H, W] and the sky mask."""
    device = depths.device
    size = depths.shape[-1]
    r, f = rays(size, fov, device)
    length = r.norm(dim=-1)
    d = directions(height, width, device)
    logs, weights, sky = [], [], torch.zeros(height, width, device=device)
    for (yaw, pitch), depth, s in zip(VIEWS, depths, skies):
        local = d @ look(yaw, pitch, device)
        z = local[..., 2].clamp(min=1e-6)
        xy = local[..., :2] / z[..., None] * f / (size / 2)
        edge = (1 - xy.abs().amax(-1)).clamp(min=0) * (local[..., 2] > 0)
        maps = torch.stack([(depth.clamp(min=1e-3) * length).log(), s])[None]
        got = F.grid_sample(maps, xy[None], mode="bilinear", padding_mode="border", align_corners=False)[0]
        logs.append(got[0])
        weights.append(edge)
        sky += got[1] * edge
    logs, weights = torch.stack(logs), torch.stack(weights)
    total = weights.sum(0).clamp(min=1e-6)
    sky = sky / total > 0.5
    solid = weights * ~sky
    shift = torch.zeros(len(logs), device=device)
    for _ in range(60):
        mean = (solid * (logs + shift[:, None, None])).sum(0) / solid.sum(0).clamp(min=1e-6)
        per = solid.sum((1, 2))
        shift = torch.where(per > 1, (solid * (mean - logs)).sum((1, 2)) / per.clamp(min=1e-6), shift)
        shift = shift - shift.mean()
    # A cube of the weight keeps the blend short, so two views' edges don't ghost.
    w = weights**3
    merged = (w * (logs + shift[:, None, None])).sum(0) / w.sum(0).clamp(min=1e-9)
    return merged.exp(), sky


def floor_height(dist, sky):
    """How far the ground is below the eye: the middle height of what lies steeply underfoot."""
    h, w = dist.shape
    d = directions(h, w, dist.device)
    under = (d[..., 1] > 0.8) & ~sky
    if under.sum() < 10:
        return None
    return float((dist * d[..., 1])[under].median())


def open_ways(dist, count, floor, apart=100, most=100.0):
    """The directions with the most room to walk, widest first: [(azimuth in degrees, metres)].

    `floor` is how far the ground is below the eye: the ground itself is no obstacle."""
    h, w = dist.shape
    d = directions(h, w, dist.device)
    lat = torch.rad2deg(torch.asin(d[..., 1].clamp(-1, 1)))
    lon = torch.rad2deg(torch.atan2(d[..., 0], d[..., 2]))
    band = (lat > -10) & (lat < 30)
    flat = dist * (1 - d[..., 1] ** 2).sqrt()
    flat = torch.where(dist * d[..., 1] > 0.8 * floor, torch.full_like(flat, most), flat).clamp(max=most)
    rooms = []
    for az in range(-180, 180, 10):
        near = ((lon - az + 180) % 360 - 180).abs() < 12
        rooms.append((az, float(flat[band & near].quantile(0.1))))
    chosen = []
    for az, room in sorted(rooms, key=lambda r: -r[1]):
        if all(abs((az - c + 180) % 360 - 180) >= apart for c, _ in chosen):
            chosen.append((az, room))
        if len(chosen) == count:
            break
    return chosen


def turn(pano, azimuth):
    """The panorama turned so `azimuth` degrees is its middle (to the nearest pixel)."""
    return torch.roll(pano, -round(azimuth / 360 * pano.shape[1]), dims=1)


def edges(dist, tolerance=0.05):
    """Pixels on a jump in depth: nothing should be stretched across those."""
    x = dist[None, None]
    x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
    x = F.pad(x, (0, 0, 1, 1), mode="replicate")
    hi = F.max_pool2d(x, 3, 1)
    lo = -F.max_pool2d(-x, 3, 1)
    return ((hi - lo) / dist > tolerance)[0, 0]


def warp(pano, dist, position, height, width, detail=2):
    """The panorama as seen from `position`: picture, which pixels it reaches, and distance.

    What was hidden from the first eye comes back empty: that is what the video model paints."""
    device = dist.device
    h, w = dist.shape
    solid = ~edges(dist)
    d = directions(h * detail, w * detail, device)
    near = dict(mode="nearest")
    p = d * sample(dist[..., None], d)
    keep = sample(solid[..., None].float(), d, **near)[..., 0] > 0.5
    p = p[keep] - torch.as_tensor(position, device=device, dtype=torch.float32)
    color = sample(pano, d)[keep]
    far = p.norm(dim=-1)
    u, v = to_uv(p)
    i = (v * height).long().clamp(0, height - 1) * width + (u * width).long() % width
    z = torch.full((height * width,), math.inf, device=device).scatter_reduce(0, i, far, "amin")
    front = far <= z[i] * 1.03
    n = torch.zeros(height * width, device=device).index_add(0, i[front], torch.ones_like(far[front]))
    c = torch.zeros(height * width, pano.shape[2], device=device).index_add(0, i[front], color[front])
    c = (c / n.clamp(min=1)[:, None]).reshape(height, width, -1)
    z = z.reshape(height, width)
    hit = n.reshape(height, width) > 0
    # Pinholes between points that spread apart as the eye nears them, not real gaps.
    k = torch.ones(1, 1, 3, 3, device=device)
    for _ in range(2):
        m = hit.float()[None, None]
        count = F.conv2d(F.pad(m, (1, 1, 0, 0), mode="circular"), k, padding=(1, 0))[0, 0]
        stack = torch.cat([c, z.nan_to_num(posinf=0)[..., None]], -1) * m[0, 0, ..., None]
        s = F.conv2d(F.pad(stack.permute(2, 0, 1)[:, None], (1, 1, 0, 0), mode="circular"), k, padding=(1, 0))
        fill = ~hit & (count >= 5)
        s = s[:, 0].permute(1, 2, 0)[fill] / count[fill][:, None]
        c[fill], z[fill] = s[:, :-1], s[:, -1]
        hit = hit | fill
    return c * hit[..., None], hit, z


def match_color(frame, reference, mask):
    """The frame with each channel's level and contrast brought to the reference's where both show
    the same thing: a video model drifts in colour along a walk, and splats would keep the drift."""
    if mask.sum() < 1000:
        return frame
    a, b = frame[mask], reference[mask]
    gain = (b.std(0) / a.std(0).clamp(min=1e-4)).clamp(0.8, 1.25)
    return ((frame - a.mean(0)) * gain + b.mean(0)).clamp(0, 1)
