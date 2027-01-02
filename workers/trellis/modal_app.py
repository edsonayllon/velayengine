"""The TRELLIS worker on a rented GPU (Modal): ComfyUI with its built-in TRELLIS.2 nodes and
`worker.py --backend comfy` in one container that is billed by the second and stops when idle.

    pip install modal && modal setup                      # once: sign in
    modal secret create velay-worker VELAY_WORKER_KEY=... # once: the key the engine must send
    modal run workers/trellis/modal_app.py::setup_app     # once: the model files, into a volume
    modal deploy workers/trellis/modal_app.py             # prints the worker's URL

Then give the engine the URL and the key:

    velay call platform.set_worker '{"worker":"trellis","url":"https://...modal.run"}'
    velay call platform.set_key '{"provider":"trellis","key":"..."}'

`trellis2_api.json` beside this file is the graph the worker runs: ComfyUI's
`3d_pixal3d_trellis2_image_to_model` template (templates 0.11.105, ComfyUI v0.45.0) saved in API
format (Workflow > Export (API)), with one change: the template measures the picture's camera angle
with MoGe, whose weights are non-commercial, and this graph has a number in its place
(`camera_angle_x`, which a request sets with `fov`). Take MoGe out again after exporting a newer
template. Depth Anything 3 Base (Apache-2.0) can't stand in for it: given one picture, it answered
about 39 degrees whatever the lens.
To make or change it, `modal serve workers/trellis/modal_app.py::ui_app` opens ComfyUI itself at
a temporary address for as long as the command runs. Nothing guards that address, so stop the
command when the graph is saved.

Every model file may be used commercially (checked 2027-01-01 on the makers' own pages, since a
repackaged copy can name the wrong licence). Check again before adding one:
- TRELLIS.2 (Microsoft), Pixal3D (Tencent) and BiRefNet: MIT.
- `dino_v3_L_naf_fp32`: NAF is Apache-2.0. DINOv3 is under Meta's DINOv3 License, which allows
  commercial use but not military, weapons, nuclear or espionage use, and asks anyone who passes the
  model itself on to include the licence:
  https://ai.meta.com/resources/models-and-libraries/dinov3-license/
"""

import os
import pathlib
import subprocess
import time
import urllib.error
import urllib.request

import modal

HERE = pathlib.Path(__file__).parent
COMFY = "/root/ComfyUI"
MODELS = "/models"
# The first release with every node the template uses is 0.34; this is the one last tried.
COMFY_VERSION = "v0.45.0"
# 24 GB is the least TRELLIS.2 runs in. Timings in the model's README are for an H100, which
# Modal rents only to accounts with a payment method; VELAY_TRELLIS_GPU picks another card.
GPU = os.environ.get("VELAY_TRELLIS_GPU", "H100")

# (Hugging Face repository, file): the files the template loads. The folder a file is in is the
# ComfyUI models folder it belongs to.
FILES = [
    ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors"),
    ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors"),
    ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors"),
    ("Comfy-Org/Pixal3D", "vae/trellis_2_shape_vae_bf16.safetensors"),
    ("Comfy-Org/Pixal3D", "vae/trellis_2_texture_vae_bf16.safetensors"),
    ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors"),
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        f"git clone --depth 1 --branch {COMFY_VERSION} https://github.com/Comfy-Org/ComfyUI {COMFY}",
        f"pip install -r {COMFY}/requirements.txt huggingface_hub",
    )
    .add_local_file(HERE / "worker.py", "/root/worker.py")
)
WORKFLOW = HERE / "trellis2_api.json"
if WORKFLOW.exists():
    image = image.add_local_file(WORKFLOW, "/root/trellis2_api.json")

app = modal.App("velay-trellis")
ui_app = modal.App("velay-trellis-ui")
# Its own app, so the files can be fetched before the account may rent a GPU.
setup_app = modal.App("velay-trellis-setup")
volume = modal.Volume.from_name("velay-trellis-models", create_if_missing=True)


@setup_app.function(image=image, volumes={MODELS: volume}, timeout=3600)
def download():
    """Fetches the model files into the volume (about 16 GB). Files already there are kept."""
    from huggingface_hub import hf_hub_download

    for repo, file in FILES:
        hf_hub_download(repo, file, local_dir=MODELS)
        print("have", file, flush=True)
    volume.commit()


def start_comfy(listen):
    """Links the volume's folders into ComfyUI's models folder, starts ComfyUI and waits for it."""
    for folder in sorted({pathlib.Path(file).parts[0] for _, file in FILES}):
        target = pathlib.Path(COMFY, "models", folder)
        if target.is_symlink():
            continue
        if target.exists():
            target.rename(target.with_name(folder + "_empty"))
        target.symlink_to(pathlib.Path(MODELS, folder))
    subprocess.Popen(["python", "main.py", "--listen", listen, "--port", "8188"], cwd=COMFY)
    for _ in range(300):
        try:
            urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2)
            return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    raise RuntimeError("ComfyUI did not start within 5 minutes")


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODELS: volume},
    secrets=[modal.Secret.from_name("velay-worker")],
    timeout=1800,
    # Seconds an idle container is kept (and billed) so the next model skips the cold start.
    scaledown_window=120,
    max_containers=1,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8765, startup_timeout=600)
def worker():
    """The engine's three calls. ComfyUI stays inside the container; only the worker is reachable."""
    if not pathlib.Path("/root/trellis2_api.json").exists():
        raise RuntimeError("no trellis2_api.json beside modal_app.py: export the graph first (see the top of this file)")
    start_comfy("127.0.0.1")
    subprocess.Popen(
        ["python", "/root/worker.py", "--backend", "comfy", "--workflow", "/root/trellis2_api.json", "--bind", "0.0.0.0"]
    )


@ui_app.function(image=image, gpu=GPU, volumes={MODELS: volume}, timeout=3600, max_containers=1)
@modal.web_server(8188, startup_timeout=600)
def ui():
    """ComfyUI itself, for saving the graph. Open to anyone with the address: `modal serve` only."""
    start_comfy("0.0.0.0")
