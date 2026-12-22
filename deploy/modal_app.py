"""Runs the published image on Modal, which stops it when nobody is using it.

Deployed by ``.github/workflows/deploy.yml``. By hand:

    pip install modal && modal token new
    LLM_API_KEY=... modal deploy deploy/modal_app.py

The server stores nothing: it loads the library published by the GitHub
Actions updater each time it starts (``LIBRARY_MODE=published``).
"""

import os
import subprocess

import modal

PORT = 8000
REPOSITORY = "ghcr.io/melvthegoat/nigerian-fintech-compliance-rag"

app = modal.App("compliance")


@app.function(
    # Images are cached by name, so each version is deployed by its own tag.
    image=modal.Image.from_registry(f"{REPOSITORY}:{os.environ.get('IMAGE_TAG') or 'latest'}"),
    secrets=[
        modal.Secret.from_dict(
            {
                "LLM_PROVIDER": os.environ.get("LLM_PROVIDER") or "gemini",
                "LLM_API_KEY": os.environ.get("LLM_API_KEY", ""),
            }
        )
    ],
    env={
        "LIBRARY_MODE": "published",
        "DATA_DIR": "/tmp/library",
        "PORT": str(PORT),
        "EMBEDDING_THREADS": "4",
        "DAILY_REQUEST_CAP": "500",
    },
    cpu=2.0,  # physical cores: four vCPUs
    memory=4096,
    min_containers=0,
    max_containers=1,
    scaledown_window=120,  # stay up between a visitor's questions
    timeout=600,
)
@modal.concurrent(max_inputs=20)
@modal.web_server(PORT, startup_timeout=180)
def web() -> None:
    """Start the site; it opens its port once the library is loaded."""
    subprocess.Popen(["python", "-m", "src.cli", "serve"], cwd="/app")
