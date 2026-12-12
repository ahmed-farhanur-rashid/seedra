"""Fetch a preset's pinned safetensors artifact and publish it once."""

import shutil
from pathlib import Path

import timm
from huggingface_hub import HfApi, hf_hub_download

from ..config import load
from ..schema import confined, file_hash, publish, publish_json
from .registry import ENCODERS


def fetch(root, name, revision=None):
    cfg = load(root, model=f"configs/models/{name}.yaml")
    tag = ENCODERS[name].weights
    pin = cfg.model.weights_revision
    expected = cfg.model.weights_sha256
    if cfg.model.name != name or (revision is not None and revision != pin):
        raise ValueError("requested checkpoint differs from the model preset")
    model = timm.get_pretrained_cfg(tag)
    dest = confined(root, "outputs/pretrained/" + tag)
    path = dest / "model.safetensors"
    if not path.exists():
        api = HfApi()
        info = api.model_info(model.hf_hub_id, revision=pin, files_metadata=True, token=False)
        artifact = next(s for s in info.siblings if s.rfilename == "model.safetensors")
        if info.sha != pin or artifact.lfs.sha256 != expected:
            raise ValueError("upstream revision or published digest differs from the preset")
        cached = Path(hf_hub_download(info.id, artifact.rfilename, revision=pin, token=False))
        if file_hash(cached) != expected:
            raise ValueError("downloaded artifact digest differs from the preset")
        with cached.open("rb") as source:
            publish(path, lambda dest: shutil.copyfileobj(source, dest))
    if file_hash(path) != expected:
        raise ValueError("local pretrained artifact digest differs from the preset")
    provenance = {
        "tag": tag,
        "revision": pin,
        "license": model.license,
        "sha256": expected,
        "file": path.relative_to(root).as_posix(),
        "source": "https://huggingface.co/" + model.hf_hub_id.rstrip("/"),
    }
    publish_json(dest / "provenance.json", provenance)
    return provenance
