"""The world worker on a rented GPU (Modal): words or a picture in, a walkable splat world out.

    pip install modal && modal setup                          # once: sign in
    modal secret create velay-worker VELAY_WORKER_KEY=...     # once: the key the engine must send
    modal secret create huggingface HF_TOKEN=...              # once: see Matrix-3D below
    modal run workers/world/modal_app.py::setup_app           # once: the model files, into a volume
    modal deploy workers/world/modal_app.py                   # prints the worker's URL

Then give the engine the URL and the key:

    velay call platform.set_worker '{"worker":"world","url":"https://...modal.run"}'
    velay call platform.set_key '{"provider":"world","key":"..."}'

Requests reach a small CPU container (`api.py`) that checks the key and hands the work to the GPU,
so asking how a job is going costs nothing to speak of, and a stranger can't start the GPU.

Licences, read at the source on 2027-01-01. Everything here may be used commercially, anywhere:

    Matrix-3D's 5B video LoRA    MIT          gated: accept its conditions on Hugging Face first
    Wan2.2-TI2V-5B               Apache-2.0
    DiffSynth-Studio (the copy
      in Matrix-3D's repository) Apache-2.0
    Qwen-Image-2512, -Edit-2509  Apache-2.0
    qwen-360-diffusion           MIT
    QWEN-EDIT_360                MIT
    Depth Anything 3 Metric      Apache-2.0   (its Large and Giant models are not)
    gsplat                       Apache-2.0
    Open3D                       MIT

Don't add what Matrix-3D's own scripts use besides: nvdiffrast, Inria's gaussian-splatting,
StableSR, FLUX.1-dev and MoGe's newer weights are non-commercial."""

import os
import pathlib
import shutil
import threading
import time
import uuid

import modal

HERE = pathlib.Path(__file__).parent
MODELS, JOBS = "/models", "/jobs"
GPU = os.environ.get("VELAY_WORLD_GPU", "H100")  # the painters need about 65 GB
KEEP = 7 * 24 * 3600

# (Hugging Face repository, revision, files wanted, folder in the volume)
FILES = [
    ("Skywork/Matrix-3D", "9f23eda5300f2a44d1256ecaf54a7808e69d7daa",
     ["checkpoints/pano_video_gen_720p_5b.safetensors"], "Matrix-3D"),
    ("Wan-AI/Wan2.2-TI2V-5B", "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
     ["*.safetensors", "*.pth", "*.json", "google/*"], "Wan2.2-TI2V-5B"),
    ("depth-anything/DA3METRIC-LARGE", "4010e39f3634a45bc60553321fb49fb760bd594e", None, "DA3METRIC-LARGE"),
    ("Qwen/Qwen-Image-2512", "25468b98e3276ca6700de15c6628e51b7de54a26", None, "Qwen-Image-2512"),
    ("ProGamerGov/qwen-360-diffusion", "f63e5de60bd27b7d9af9c64f8c591381775ea9aa",
     ["qwen-360-diffusion-2512-int8-bf16-v2.safetensors"], "qwen-360"),
    ("Qwen/Qwen-Image-Edit-2509", "d3968ef930e841f4c73640fb8afa3b306a78167e", None, "Qwen-Image-Edit-2509"),
    ("mickmumpitz/QWEN-EDIT_360", "f7626f2ca297493f04b86b9f49b0467b3d92d669", ["*.safetensors"], "qwen-edit-360"),
]

MATRIX = "https://github.com/SkyworkAI/Matrix-3D"
MATRIX_COMMIT = "3f32ef8c7de41da8ef378ec3eed32d970d73d214"
DA3 = "git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
GSPLAT = "git+https://github.com/nerfstudio-project/gsplat@v1.5.3"

small = modal.Image.debian_slim(python_version="3.11")
fetcher = small.pip_install("huggingface_hub[hf_xet]")
image = (
    modal.Image.from_registry("pytorch/pytorch:2.7.1-cuda12.6-cudnn9-devel")
    .apt_install("git", "libgl1", "libglib2.0-0", "libgomp1", "libx11-6", "ninja-build")
    .run_commands(
        # Only the DiffSynth copy is used: the rest of the repository mixes in non-commercial code.
        f"git init -q /opt/m3d && cd /opt/m3d && git remote add origin {MATRIX}"
        f" && git sparse-checkout set code/DiffSynth-Studio && git fetch -q --depth 1 origin {MATRIX_COMMIT}"
        " && git checkout -q FETCH_HEAD",
    )
    .pip_install(
        "numpy<2", "diffusers==0.36.0", "transformers==4.56.0", "peft==0.17.1", "accelerate", "safetensors",
        "sentencepiece", "protobuf", "ftfy", "einops", "imageio[ffmpeg]", "modelscope==1.28.2", "pandas",
        "controlnet-aux==0.0.7", "opencv-python-headless<4.12", "open3d==0.19.0", "omegaconf", "trimesh", "plyfile",
        "evo", "e3nn", "moviepy==1.0.3", "pillow_heif", "pycolmap", "huggingface_hub", "regex", "jaxtyping", "rich",
    )
    .run_commands(
        f"pip install --no-deps {DA3}",
        f"TORCH_CUDA_ARCH_LIST='8.0;9.0' pip install --no-deps --no-build-isolation {GSPLAT}",
    )
    .env({"PYTHONPATH": "/opt/m3d/code/DiffSynth-Studio", "HF_HUB_OFFLINE": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .run_commands(
        "python -c 'import gsplat.csrc, open3d, diffusers.pipelines.qwenimage; "
        "from diffusers import QwenImagePipeline, QwenImageEditPlusPipeline; "
        "from diffsynth.pipelines.wan_video_new import WanVideoPipelineNew; "
        "from depth_anything_3.api import DepthAnything3'"
    )
)
for name in ("geometry", "formats", "generate"):
    image = image.add_local_file(HERE / f"{name}.py", f"/root/{name}.py")
small = small.add_local_file(HERE / "api.py", "/root/api.py")

app = modal.App("velay-world")
setup_app = modal.App("velay-world-setup")
models = modal.Volume.from_name("velay-world-models", create_if_missing=True)
results = modal.Volume.from_name("velay-world-jobs", create_if_missing=True)
states = modal.Dict.from_name("velay-world-jobs", create_if_missing=True)


@setup_app.function(
    image=fetcher, volumes={MODELS: models}, secrets=[modal.Secret.from_name("huggingface")], timeout=4 * 3600
)
def download():
    """Fetches the model files into the volume (about 150 GB). Files already there are kept."""
    from huggingface_hub import snapshot_download

    for repo, revision, wanted, folder in FILES:
        snapshot_download(repo, revision=revision, allow_patterns=wanted, local_dir=f"{MODELS}/{folder}")
        models.commit()
        print("have", repo, flush=True)


@app.function(
    image=image, gpu=GPU, volumes={MODELS: models.read_only(), JOBS: results}, timeout=3600, max_containers=1,
    memory=65536, scaledown_window=20,
)
def make(job, params):
    """One world. The container stops soon after: nothing stays loaded between worlds to wait for."""
    import sys

    sys.path.insert(0, "/root")
    import generate

    def say(progress, step):
        states[job] = {**states[job], "progress": round(progress, 3), "step": step}
        print(f"{progress:.2f} {step}", flush=True)

    try:
        files = generate.run(params, MODELS, f"{JOBS}/{job}", say)
        results.commit()
        states[job] = {**states[job], "status": "done", "progress": 1.0, "step": "done", "files": files}
    except Exception as e:
        results.commit()
        states[job] = {**states[job], "status": "failed", "error": f"{type(e).__name__}: {e}"[:600]}
        raise
    for old in pathlib.Path(JOBS).iterdir():
        if time.time() - old.stat().st_mtime > KEEP:
            shutil.rmtree(old, ignore_errors=True)
            states.pop(old.name, None)
            states.pop(f"{old.name}.call", None)
    results.commit()


class Jobs:
    """What `api.app` needs, over Modal: the GPU function, a dictionary of states, a volume of files."""

    def __init__(self):
        self.reading = threading.Lock()

    def start(self, params):
        job = uuid.uuid4().hex
        states[job] = {"status": "pending", "progress": 0.0, "step": "waiting for a GPU"}
        call = make.spawn(job, params)
        states[f"{job}.call"] = call.object_id
        return job

    def status(self, job):
        state = states.get(job)
        if state and state["status"] == "pending" and (call := states.get(f"{job}.call")):
            try:
                modal.FunctionCall.from_id(call).get(timeout=0)
            except (TimeoutError, modal.exception.TimeoutError) as e:
                # Modal's own "the function ran out of time" is a kind of TimeoutError too.
                if isinstance(e, modal.exception.FunctionTimeoutError):
                    state = {**state, "status": "failed", "error": "the world took over an hour and was stopped"}
            except Exception as e:  # the container died without a word, out of memory for one
                state = {**states.get(job, state)}
                if state["status"] == "pending":
                    state.update(status="failed", error=f"the GPU container stopped: {e}"[:600])
        return state

    def read(self, job, name):
        with self.reading:  # a volume can't be reloaded while another call has a file of it open
            results.reload()
            return pathlib.Path(JOBS, job, name).read_bytes()


@app.function(
    image=small, volumes={JOBS: results}, secrets=[modal.Secret.from_name("velay-worker")], max_containers=2,
    scaledown_window=60, memory=512,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def worker():
    import sys

    sys.path.insert(0, "/root")
    import api

    return api.app(Jobs(), os.environ["VELAY_WORKER_KEY"])
