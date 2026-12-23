"""Fetch an encoder's pinned safetensors artifact and publish it once."""

import shutil
from pathlib import Path

import timm
from huggingface_hub import HfApi, hf_hub_download

from ..schema import confined, file_hash, publish, publish_json
from .pins import PINS
from .registry import ENCODERS


def fetch(root, name, revision=None):
    pin, expected = PINS[name]
    tag = ENCODERS[name].weights
    if revision is not None and revision != pin:
        raise ValueError("requested checkpoint differs from the encoder pin")
    model = timm.get_pretrained_cfg(tag)
    dest = confined(root, "outputs/pretrained/" + tag)
    path = dest / "model.safetensors"
    if not path.exists():
        api = HfApi()
        info = api.model_info(model.hf_hub_id, revision=pin, files_metadata=True, token=False)
        artifact = next(s for s in info.siblings if s.rfilename == "model.safetensors")
        if info.sha != pin or artifact.lfs.sha256 != expected:
            raise ValueError("upstream revision or published digest differs from the encoder pin")
        cached = Path(hf_hub_download(info.id, artifact.rfilename, revision=pin, token=False))
        if file_hash(cached) != expected:
            raise ValueError("downloaded artifact digest differs from the encoder pin")
        with cached.open("rb") as source:
            publish(path, lambda dest: shutil.copyfileobj(source, dest))
    if file_hash(path) != expected:
        raise ValueError("local pretrained artifact digest differs from the encoder pin")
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
