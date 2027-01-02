"""The image worker on a rented GPU (Modal), billed by the second and stopped when idle.

    pip install modal && modal setup                      # once: sign in
    modal secret create velay-worker VELAY_WORKER_KEY=... # once: skip it if another worker made it
    modal run workers/image/modal_app.py::setup_app       # once: the model files, into a volume
    modal deploy workers/image/modal_app.py               # prints the worker's URL

Then give the engine the URL and the key:

    velay call platform.set_worker '{"worker":"image","url":"https://...modal.run"}'
    velay call platform.set_key '{"provider":"image","key":"..."}'

The key can be left out when the object worker (`workers/trellis`) uses the same secret: the
engine then sends its `trellis` key. Anyone with the address can wake the GPU through /health, so
keep the address private.

The model is FLUX.2 [klein] 4B: Apache-2.0, its parts included, and it takes reference pictures.
On an A10 a one-megapixel picture took 3 to 4 seconds, 6 with a reference, and waking up 23.
"""

import os
import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).parent
MODELS_DIR = "/models"
# The model peaks at 18.6 GB, so a 24 GB card holds it.
GPU = os.environ.get("VELAY_IMAGE_GPU", "A10")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .add_local_file(HERE / "worker.py", "/root/worker.py")
    .add_local_file(HERE / "requirements.txt", "/root/requirements.txt")
)

app = modal.App("velay-image")
setup_app = modal.App("velay-image-setup")
volume = modal.Volume.from_name("velay-image-models", create_if_missing=True)


@setup_app.function(image=image, volumes={MODELS_DIR: volume}, timeout=3600)
def download():
    """Fetches the model into the volume (16 GB). Files already there are kept."""
    import sys

    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/root")
    import worker

    # The single-file checkpoint repeats the weights in the folders; pictures are for the web page.
    skip = ["flux-2-klein-4b.safetensors", "*.jpg", "assets/*"]
    snapshot_download(worker.REPO, local_dir=f"{MODELS_DIR}/{worker.MODEL}", ignore_patterns=skip)
    volume.commit()
    print("have", worker.MODEL, flush=True)


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: volume.read_only()},
    secrets=[modal.Secret.from_name("velay-worker")],
    timeout=1800,
    # Seconds an idle container is kept, and billed, so the next picture skips the start-up.
    scaledown_window=60,
    # One container: jobs live in its memory, so a poll has to reach the one that has the job.
    max_containers=1,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(8766, startup_timeout=120)
def worker():
    """The engine's calls. The server answers at once; jobs wait for the model."""
    subprocess.Popen(
        ["python", "/root/worker.py", "--bind", "0.0.0.0", "--models", MODELS_DIR]
    )
