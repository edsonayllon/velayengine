"""One world, start to finish, on one GPU: words or a picture in, walkable splats out.

    1. panorama   Qwen-Image-2512 with a 360° LoRA (words), or Qwen-Image-Edit-2509 with one
                  (a picture); or the request's own panorama
    2. depth      Depth Anything 3 Metric on overlapping views, joined into one distance map
    3. walks      for each direction with room: the panorama as it would look from 81 places along
                  the way, with holes where new things come into sight, which Matrix-3D's video
                  model (a LoRA on Wan2.2 5B) paints
    4. splats     gsplat fits Gaussians to the panorama and every painted frame
    5. files      `.spz` at three sizes, a collider, the panorama and `_meta.json`

It is Matrix-3D's recipe (https://github.com/SkyworkAI/Matrix-3D) with the parts that bar
commercial use replaced: `geometry.warp` for nvdiffrast, gsplat for Inria's trainer, Qwen-Image
for FLUX.1-dev, Depth Anything 3 for MoGe, and no StableSR or VEnhancer upscaling."""

import gc
import json
import math
import pathlib
import time

import geometry as geo
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

FAR, SKY = 150.0, 300.0  # metres: where depth stops being believed, and where the sky is put
FRAMES, FRAME_H, FRAME_W = 81, 704, 1408  # what Matrix-3D's 5B model was trained on
KEYFRAMES = (20, 40, 60, 80)
DEPTH_FOV, DEPTH_SIZE = 90, 504
STYLE = "equirectangular, 360 degree panorama with equirectangular projection, "
QUALITY = (
    " The video is of high quality, and the view is very clear. High quality, masterpiece, best quality, highres, "
    "ultra-detailed, fantastic."
)
POOR = (
    "The video is not of a high quality, it has a low resolution. Distortion. strange artifacts. flickering. "
    "worst quality. low quality"
)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def to_tensor(image):
    return torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255).cuda()


def to_image(t):
    return Image.fromarray((t.clamp(0, 1) * 255).round().byte().cpu().numpy())


# ---- 1. panorama


def paint_panorama(models, prompt, image, seed):
    """A 2048x1024 panorama from words, or around a picture."""
    generator = torch.Generator("cuda").manual_seed(seed)
    size = dict(width=2048, height=1024)
    if image is None:
        from diffusers import QwenImagePipeline

        pipe = QwenImagePipeline.from_pretrained(models / "Qwen-Image-2512", torch_dtype=torch.bfloat16)
        pipe.load_lora_weights(models / "qwen-360", weight_name="qwen-360-diffusion-2512-int8-bf16-v2.safetensors")
        args = dict(prompt=STYLE + prompt, num_inference_steps=30, true_cfg_scale=4.0, negative_prompt=" ")
    else:
        from diffusers import QwenImageEditPlusPipeline

        pipe = QwenImageEditPlusPipeline.from_pretrained(models / "Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16)
        name = "251018_MICKMUMPITZ_QWEN-EDIT_360_03.safetensors"
        pipe.load_lora_weights(models / "qwen-edit-360", weight_name=name)
        # The LoRA was trained on pictures set in the middle of a white page.
        page = Image.new("RGB", (2048, 1024), "white")
        photo = image.convert("RGB")
        photo.thumbnail((820, 640), Image.LANCZOS)
        page.paste(photo, ((2048 - photo.width) // 2, (1024 - photo.height) // 2))
        scene = prompt or "the scene in the picture"
        text = (
            f"Create a 360 panoramic image of {scene}. An HDRI image captured on a 360 degree camera, insta 360, "
            "equirectangular projection. Keep the style the same."
        )
        args = dict(image=[page], prompt=text, num_inference_steps=30, true_cfg_scale=2.5, negative_prompt=" ")
    pipe.to("cuda")
    pipe.vae.enable_tiling()
    out = pipe(**args, **size, generator=generator).images[0]
    del pipe
    free()
    return out


def close_seam(pano, width=48):
    """The step between the left and right edges, spread over the pixels beside it."""
    step = (pano[:, 0] - pano[:, -1]) / 2
    step = F.avg_pool1d(step.T[None], 31, 1, 15, count_include_pad=False)[0].T[:, None]
    ramp = torch.linspace(1, 0, width, device=pano.device)[None, :, None]
    pano = pano.clone()
    pano[:, :width] -= step * ramp
    pano[:, -width:] += step * ramp.flip(1)
    return pano.clamp(0, 1)


# ---- 2. depth


class Depth:
    """Depth Anything 3 Metric, on a whole panorama."""

    def __init__(self, models):
        from depth_anything_3.api import DepthAnything3

        self.model = DepthAnything3.from_pretrained(str(models / "DA3METRIC-LARGE")).cuda().eval()

    def __call__(self, pano):
        """Distance in metres [H, W] and the sky mask."""
        rays, focal = geo.rays(DEPTH_SIZE, DEPTH_FOV, "cuda")
        depths, skies = [], []
        for yaw, pitch in geo.VIEWS:
            view = geo.sample(pano, rays @ geo.look(yaw, pitch, "cuda").T)
            got = self.model.inference([np.asarray(to_image(view))], process_res=DEPTH_SIZE)
            # The model answers for a 300-pixel focal length.
            depths.append(torch.from_numpy(got.depth[0]).float().cuda() * focal / 300)
            sky = got.sky[0] if got.sky is not None else np.zeros_like(got.depth[0])
            skies.append(torch.from_numpy(np.asarray(sky, np.float32)).cuda())
        return geo.merge_views(torch.stack(depths), torch.stack(skies), DEPTH_FOV, *pano.shape[:2])


def settle(near, reference, hit):
    """`near` brought to agree with `reference` where both see the same thing, and smoothly so in
    between: a second look at a place never has quite the first one's scale."""
    both = hit & (reference < FAR) & (near < FAR)
    if both.sum() < 500:
        return near
    ratio = (reference / near).log().clamp(-1, 1) * both
    small = lambda x: F.interpolate(x[None, None].float(), (44, 88), mode="area")
    k = torch.exp(-torch.linspace(-2, 2, 21, device=near.device) ** 2)

    def blur(x):
        x = F.conv2d(F.pad(x, (10, 10, 0, 0), mode="circular"), k[None, None, None])
        return F.conv2d(F.pad(x, (0, 0, 10, 10)), k[None, None, :, None])

    middle = (reference / near).log()[both].median().clamp(-1, 1)
    fix = (blur(small(ratio)) + middle) / (blur(small(both)) + 1)
    return near * F.interpolate(fix, near.shape, mode="bilinear")[0, 0].exp()


# ---- 3. walks


class Painter:
    """Matrix-3D's 5B panorama video model: fills what a walk uncovers."""

    def __init__(self, models):
        from diffsynth import load_state_dict
        from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipelineNew
        from peft import LoraConfig, inject_adapter_in_model

        wan = models / "Wan2.2-TI2V-5B"
        part = lambda path: ModelConfig(path=path, offload_device="cpu")
        self.pipe = WanVideoPipelineNew.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=[
                part(str(wan / "models_t5_umt5-xxl-enc-bf16.pth")),
                part(sorted(str(p) for p in wan.glob("diffusion_pytorch_model-*.safetensors"))),
                part(str(wan / "Wan2.2_VAE.pth")),
            ],
            tokenizer_config=ModelConfig(path=str(wan / "google/umt5-xxl")),
            redirect_common_files=False,
        )
        lora = LoraConfig(r=48, lora_alpha=48.0, target_modules=["q", "k", "v", "o", "ffn.0", "ffn.2"])
        dit = inject_adapter_in_model(lora, self.pipe.dit)
        weights = load_state_dict(str(models / "Matrix-3D/checkpoints/pano_video_gen_720p_5b.safetensors"))
        extra = dit.load_state_dict(weights, strict=False).unexpected_keys
        if extra:
            raise RuntimeError(f"Matrix-3D's weights don't fit this model: {extra[:3]} and {len(extra) - 3} more")
        self.pipe.enable_vram_management(num_persistent_param_in_dit=None)

    def __call__(self, prompt, frames, masks, seed, steps):
        cond = [to_image(f) for f in frames]
        mask = [Image.fromarray(np.repeat((m.cpu().numpy() * 255).astype(np.uint8)[..., None], 3, 2)) for m in masks]
        video = self.pipe(
            prompt=prompt + QUALITY,
            negative_prompt=POOR,
            seed=seed,
            tiled=True,
            height=FRAME_H,
            width=FRAME_W,
            input_image=cond[0],
            num_frames=FRAMES,
            num_inference_steps=steps,
            cond_video=cond,
            cond_mask=mask,
        )
        return torch.stack([torch.from_numpy(np.asarray(f.convert("RGB"))) for f in video])


# ---- 4. splats


def scatter(points, color, spacing):
    """Splats for surface points: round, as wide as the gaps between them."""
    return {"points": points, "color": color, "size": points.new_full((len(points),), 1.0) * spacing}


def pick(weight, count):
    """`count` pixels of a panorama, drawn by weight (an equal share of the sphere each)."""
    h, w = weight.shape
    lat = ((torch.arange(h, device=weight.device) + 0.5) / h - 0.5) * math.pi
    p = (weight * lat.cos()[:, None]).flatten()
    count = min(count, int((p > 0).sum()))
    # Gumbel's trick: torch.multinomial stops at 2^24 choices.
    noise = -torch.log(-torch.log(torch.rand_like(p).clamp(1e-9, 1 - 1e-7)))
    return (p.clamp(min=1e-12).log() + noise).masked_fill(p <= 0, -math.inf).topk(count).indices


def ssim(a, b):
    """Structural likeness of two pictures [H, W, 3]."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / 4.5)
    k = (g[:, None] * g[None] / g.sum() ** 2).expand(3, 1, 11, 11)
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    blur = lambda x: F.conv2d(x, k, groups=3)
    ma, mb = blur(a), blur(b)
    va, vb, ab = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * ab + 9e-4)) / ((ma**2 + mb**2 + 1e-4) * (va + vb + 9e-4))).mean()


class Splats:
    """The world's Gaussians, started on the surfaces the depth found and then fitted."""

    def __init__(self, parts):
        cat = lambda k: torch.cat([p[k] for p in parts])
        self.base, color, size = cat("points"), cat("color"), cat("size")
        self.reach = self.base.norm(dim=-1, keepdim=True).clamp(min=0.5)
        n = len(self.base)
        quats = torch.zeros(n, 4, device="cuda")
        quats[:, 0] = 1
        make = lambda x: torch.nn.Parameter(x.contiguous())
        # Moves are measured against a splat's distance, so a far hill and a near stone both settle.
        self.move = make(torch.zeros(n, 3, device="cuda"))
        self.logs = make(size.clamp(min=1e-4).log()[:, None].repeat(1, 3))
        self.quats = make(quats)
        self.opacity = make(torch.full((n,), 2.0, device="cuda"))
        self.color = make(color.clone())

    def means(self):
        return self.base + self.move * self.reach

    def render(self, c2w, focal, size):
        from gsplat import rasterization

        view = torch.linalg.inv(c2w)[None]
        k = torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], device="cuda")[None].float()
        out, alpha, _ = rasterization(
            self.means(), self.quats, self.logs.exp(), self.opacity.sigmoid(), self.color, view, k, size, size,
            near_plane=0.05, far_plane=1000, render_mode="RGB+ED", rasterize_mode="antialiased", packed=True,
        )
        return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]

    def fit(self, shots, steps, progress):
        """`shots`: [{pano, position, dist?}], the first being the panorama it began with."""
        rates = {"move": 2e-4, "logs": 5e-3, "quats": 1e-3, "opacity": 3e-2, "color": 2.5e-3}
        opt = torch.optim.Adam([{"params": [getattr(self, k)], "lr": r} for k, r in rates.items()], eps=1e-15)
        fade = torch.optim.lr_scheduler.ExponentialLR(opt, 0.1 ** (1 / steps))
        # The renderer smooths splats to its pixels, so gaps smaller than one never show here but do on
        # a sharper screen. The closer lens finds them.
        size = 512
        lenses = [geo.rays(size, fov, "cuda") for fov in (75, 35)]
        rng = np.random.default_rng(0)
        for step in range(steps):
            shot = shots[0] if rng.random() < 0.35 else shots[rng.integers(len(shots))]
            rays, focal = lenses[int(rng.random() < 0.4)]
            length = rays.norm(dim=-1)
            pitch = math.degrees(math.asin(rng.uniform(-1, 1)))
            turn = geo.look(rng.uniform(0, 360), pitch, "cuda")
            c2w = torch.eye(4, device="cuda")
            c2w[:3, :3], c2w[:3, 3] = turn, shot["position"]
            dirs = rays @ turn.T
            want = geo.sample(shot["pano"].float() / 255, dirs)
            got, depth, alpha = self.render(c2w, focal, size)
            loss = 0.8 * (got - want).abs().mean() + 0.2 * (1 - ssim(got, want)) + 0.05 * (1 - alpha).mean()
            if shot.get("dist") is not None:
                far = geo.sample(shot["dist"][..., None], dirs, "nearest")[..., 0]
                solid = far < FAR
                off = ((depth * length).clamp(min=1e-2).log() - far.log()).abs().clamp(max=0.5)
                loss = loss + 0.1 * (off * solid).mean()
            # Needles and sheets look right from the path and wrong a step beside it.
            wide = self.logs.exp().amax(-1) / self.reach[:, 0]
            loss = loss + 2.0 * (wide - 0.02).clamp(min=0).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            fade.step()
            if step % 200 == 0:
                progress(step / steps)
        return float(loss.detach())

    @torch.no_grad()
    def arrays(self):
        keep = self.opacity.sigmoid() > 0.05
        fields = (self.means(), self.logs.exp(), self.quats, self.opacity.sigmoid(), self.color.clamp(0, 1))
        return [f[keep].cpu().numpy() for f in fields]


@torch.no_grad()
def collider(splats, positions):
    """A mesh of the surfaces around the walks, from the splats' own depth."""
    import open3d as o3d

    size, voxel, trunc = 384, 0.08, 20.0
    _, focal = geo.rays(size, DEPTH_FOV)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel, voxel * 4, o3d.pipelines.integration.TSDFVolumeColorType.NoColor
    )
    camera = o3d.camera.PinholeCameraIntrinsic(size, size, focal, focal, size / 2, size / 2)
    for position in positions:
        for yaw, pitch in geo.VIEWS:
            c2w = torch.eye(4, device="cuda")
            c2w[:3, :3], c2w[:3, 3] = geo.look(yaw, pitch, "cuda"), position
            _, depth, alpha = splats.render(c2w, focal, size)
            depth = torch.where((alpha > 0.7) & (depth < trunc), depth, 0).float().cpu().numpy()
            blank = o3d.geometry.Image(np.zeros((size, size, 3), np.uint8))
            frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
                blank, o3d.geometry.Image(np.ascontiguousarray(depth)), 1.0, trunc, False
            )
            volume.integrate(frame, camera, np.linalg.inv(c2w.cpu().numpy().astype(np.float64)))
    mesh = volume.extract_triangle_mesh()
    label, count, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(count)[np.asarray(label)] < 300)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > 60_000:
        mesh = mesh.simplify_quadric_decimation(60_000)
    return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.uint32)


# ---- the whole


def run(p, models, out, say):
    """Makes the world `p` asks for (see api.check) in the folder `out`; returns its file names.

    `say(progress, step)` is called as it goes, with progress 0..1."""
    import formats

    models, out = pathlib.Path(models), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed, times, start = p.get("seed", 0), {}, time.time()
    torch.manual_seed(seed)

    def lap(name):
        nonlocal start
        times[name], start = round(time.time() - start, 1), time.time()

    say(0.02, "panorama")
    image = None
    if "image" in p:
        (out / "input").write_bytes(p["image"])
        image = Image.open(out / "input")
        image = ImageOps.exif_transpose(image)  # phones store a picture sideways and say so
    if p.get("panorama"):
        if abs(image.width / image.height - 2) > 0.02:
            raise ValueError(f"a panorama is twice as wide as high; this one is {image.width}x{image.height}")
        picture = image.convert("RGB").resize((2048, 1024), Image.LANCZOS)
    else:
        picture = paint_panorama(models, p["prompt"], image, seed)
    pano = close_seam(to_tensor(picture))
    to_image(pano).save(out / "world_pano.png")
    lap("panorama")

    say(0.2, "depth")
    see = Depth(models)
    dist, sky = see(pano)
    dist = torch.where(sky, torch.full_like(dist, SKY), dist.clamp(0.1, FAR))
    # The world is scaled so the ground is at eye height; without ground in sight, the model's metres stand.
    measured = geo.floor_height(dist, sky)
    wanted = p.get("eye_height", 1.6)
    scale = wanted / measured if measured else 1.0
    if "eye_height" not in p and not 0.4 < scale < 2.5:
        scale = 1.0
    dist = torch.where(sky, dist, dist * scale)
    floor = measured * scale if measured else wanted
    lap("depth")

    np.save(out / "depth.npy", dist[::2, ::2].cpu().numpy().astype(np.float16))  # for finding out why a walk went wrong
    ways = geo.open_ways(dist, p.get("paths", 2), floor)
    painter = Painter(models)
    lap("video_load")
    shots = [{"pano": (pano * 255).byte(), "position": torch.zeros(3, device="cuda"), "dist": dist}]
    budget = p.get("splats", 1_500_000)
    share = budget // 2 if ways else budget
    d = geo.directions(*dist.shape, "cuda")
    i = pick(torch.ones_like(dist), share)
    parts = [scatter((d * dist[..., None]).reshape(-1, 3)[i], pano.reshape(-1, 3)[i],
                     dist.flatten()[i] * math.sqrt(4 * math.pi / share) * 0.6)]
    walks = []
    for n, (azimuth, room) in enumerate(ways):
        say(0.25 + 0.4 * n / len(ways), f"walk {n + 1} of {len(ways)}")
        length = min(room * 0.6, 12.0)
        a = math.radians(azimuth)
        ahead = torch.tensor([math.sin(a), 0, math.cos(a)], device="cuda")
        # The model only knows walks toward the middle of the picture, so the world is turned to face this one.
        seen = [geo.warp(geo.turn(pano, azimuth), geo.turn(dist, azimuth), [0, 0, length * f / (FRAMES - 1)],
                         FRAME_H, FRAME_W) for f in range(FRAMES)]
        first = F.interpolate(geo.turn(pano, azimuth).permute(2, 0, 1)[None], (FRAME_H, FRAME_W), mode="area")
        frames = [first[0].permute(1, 2, 0)] + [s[0] for s in seen[1:]]
        masks = [torch.ones_like(seen[0][1])] + [s[1] for s in seen[1:]]
        video = painter(p["prompt"] or "A quiet place with no people.", frames, masks, seed + n, p.get("steps", 50))
        for f in (0, 40, 80):
            to_image(torch.cat([frames[f], video[f].cuda().float() / 255])).save(out / f"walk{n}_{f:02}.jpg")
        for f in range(1, FRAMES):
            painted = geo.match_color(video[f].cuda().float() / 255, frames[f], masks[f])
            position = ahead * length * f / (FRAMES - 1)
            shot = {"pano": (geo.turn(painted, -azimuth) * 255).byte(), "position": position}
            if f in KEYFRAMES:
                near, blue = see(painted)
                near = settle(near.clamp(0.1, FAR), seen[f][2].nan_to_num(posinf=SKY), masks[f] & ~blue)
                near = torch.where(blue, torch.full_like(near, SKY), near.clamp(0.1, FAR))
                fresh = geo.turn((~masks[f]).float(), -azimuth)
                near, painted = geo.turn(near, -azimuth), geo.turn(painted, -azimuth)
                shot["dist"] = near
                e = geo.directions(FRAME_H, FRAME_W, "cuda")
                # Mostly what the first eye couldn't see; a little everywhere, for what is now closer.
                count = budget // 2 // (len(ways) * len(KEYFRAMES))
                j = pick(fresh + 0.15 * (near < room), count)
                parts.append(scatter((e * near[..., None]).reshape(-1, 3)[j] + position, painted.reshape(-1, 3)[j],
                                     near.flatten()[j] * math.pi / FRAME_H * 0.7))
            shots.append(shot)
        walks.append([[0.0, 0.0, 0.0], (ahead * length).tolist()])
        del seen, frames, masks, video
        free()
    del painter, see
    free()
    lap("walks")

    say(0.66, "splats")
    splats = Splats(parts)
    loss = splats.fit(shots, 6000, lambda f: say(0.66 + 0.24 * f, "splats"))
    lap("splats")

    say(0.91, "files")
    places = [torch.zeros(3)] + [torch.tensor(w[1]) * t for w in walks for t in (0.25, 0.5, 0.75, 1.0)]
    vertices, triangles = collider(splats, places)
    points, scales, quats, opacity, color = splats.arrays()
    points, quats = formats.upright(points, floor), formats.upright_rotations(quats)
    names = []

    def put(name, data):
        (out / name).write_bytes(data)
        names.append(name)

    for suffix, count in (("", len(points)), ("_500k", 500_000), ("_100k", 100_000)):
        keep, grow = formats.thin(points, scales, opacity, count)
        put(f"world{suffix}.spz", formats.spz(points[keep], scales[keep] * grow, quats[keep], opacity[keep], color[keep]))
    meta = {
        "convention": "velay_y_up",
        "semantics": {"metric_scale_factor": 1.0, "ground_plane_offset": 0.0},
        "eye_height": round(floor, 3),
        "walks": [[[round(float(c), 3) for c in formats.upright(np.float32(q), floor) - [0, floor, 0]] for q in w]
                  for w in walks],
        "splats": len(points),
        "collider_triangles": len(triangles),
        "prompt": p["prompt"],
        "seed": seed,
        "seconds": times,
        "final_loss": round(loss, 4),
    }
    put("world_meta.json", json.dumps(meta, indent=1).encode())
    if len(triangles):
        put("world_collider.glb", formats.collider_glb(formats.upright(vertices, floor), triangles))
    names.append("world_pano.png")
    lap("files")
    return names
