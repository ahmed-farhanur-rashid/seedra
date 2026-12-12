"""Independent parameterized prediction artifacts, sharing the historical comparison grid."""

import json
import sys
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml
from PIL import Image
from pydantic import Field, model_validator

from ..config import Options, Token
from ..data.manifest import bundle
from ..schema import canonical, confined, file_hash, fingerprint
from .cohort import cohort, comparison_image, oriented
from .methods import METHODS, SamPredictor, background_region, components, predict


class Candidate(Options):
    name: Token
    model: Literal["small", "large"]
    prompt: Literal["point_grid", "localization"]
    fallback: Literal["abstain", "validated_proposal"] = "abstain"
    agreement: float = Field(default=0.25, ge=0.25, le=1)
    min_proposal_recall: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def valid_prompt_options(self):
        if self.prompt == "point_grid" and (
            self.fallback != "abstain" or self.agreement != 0.25 or self.min_proposal_recall
        ):
            raise ValueError("proposal filters and fallback require localization prompting")
        return self


class Criteria(Options):
    max_catastrophic_rate: float = Field(default=0.05, ge=0, le=1)
    min_recall: float = Field(default=0.95, ge=0, le=1)
    min_boundary_f1: float = Field(default=0.8, ge=0, le=1)
    max_contaminated_images: int = Field(default=0, ge=0)
    min_background_rate: float = Field(default=0.9, ge=0, le=1)


class Plan(Options):
    candidates: list[Candidate] = Field(default_factory=list)
    criteria: Criteria = Criteria()


def plan(root):
    path = confined(root, "configs/segmentation.yaml")
    cfg = Plan.model_validate(yaml.safe_load(path.read_text())) if path.exists() else Plan()
    names = [v.name for v in cfg.candidates]
    if len({*METHODS, *names}) != len(METHODS) + len(names):
        raise ValueError("candidate names must be unique")
    return cfg


def pins():
    return json.loads(Path(__file__).with_name("sam_large.json").read_text())


def fetch_large(root):
    from huggingface_hub import snapshot_download

    info = pins()
    dest = root / "outputs/pretrained/sam2.1-hiera-large"
    snapshot_download(
        info["repo"],
        revision=info["revision"],
        local_dir=dest,
        allow_patterns=list(info["files"]),
        token=False,
    )
    verify_large(dest)
    return str(dest)


def verify_large(dest):
    if any(file_hash(dest / name) != digest for name, digest in pins()["files"].items()):
        raise ValueError("SAM Large weight or processor digest differs")


class Large(SamPredictor):
    def __init__(self, root, device):
        import torch
        from transformers import Sam2Model, Sam2Processor

        dest = root / "outputs/pretrained/sam2.1-hiera-large"
        verify_large(dest)
        self.device = device
        self.torch = torch
        self.processor = Sam2Processor.from_pretrained(dest, local_files_only=True)
        self.model = Sam2Model.from_pretrained(dest, local_files_only=True).to(device).eval()


def model_for(root, device, cfg):
    return (Large if cfg.model == "large" else SamPredictor)(root, device)


def calculate(raw, view, cfg, net):
    net.image(view)
    if cfg.prompt == "point_grid":
        mask = net.segment()
        return mask, "sam_grid" if mask is not None else "no_admissible_specimen"
    proposals = predict(raw, view, ["lab", "sobel"])
    proposal = None
    for key in ("lab", "sobel"):
        mask, _ = proposals[key]
        if mask is not None:
            proposal = components(mask)
            if proposal is not None:
                break
    if proposal is None:
        return None, "no_valid_localization"
    refined = net.segment(proposal)
    if refined is not None:
        overlap = (refined & proposal).sum()
        if (
            overlap / (refined | proposal).sum() >= cfg.agreement
            and overlap / proposal.sum() >= cfg.min_proposal_recall
        ):
            return refined, "refined"
    if cfg.fallback == "validated_proposal":
        return proposal, "validated_classical_fallback"
    return None, "refinement_rejected"


def directory(base, recipe, cfg, sid):
    identity = fingerprint([recipe, cfg.model_dump(), file_hash(Path(__file__)), pins()])
    return base / "candidates" / cfg.name / identity / sid


def checked(base, recipe, cfg, case, cohort_id):
    dest = directory(base, recipe, cfg, case["id"])
    meta = json.loads((dest / "meta.json").read_text())
    if (
        meta["id"] != case["id"]
        or meta["raw"] != case["raw_sha256"]
        or meta["cohort"] != cohort_id
        or meta["config"] != cfg.model_dump()
    ):
        raise ValueError("candidate prediction provenance differs")
    for filename in ("mask.png", "bg.png"):
        if file_hash(dest / filename) != meta["files"][filename]:
            raise ValueError("candidate mask digest mismatch")
    return dest, meta


def generate(root, role, device, dry=False):
    from .benchmark import recipe

    pool, index, base = cohort(root)
    cfg = plan(root)
    cases = [c for c in index["cases"] if c["role"] == role]
    if dry:
        return {
            "images": len(cases),
            "candidates": [v.model_dump() for v in cfg.candidates],
            "role": role,
        }
    if role == "verify":
        selection = base / "selection.json"
        if not selection.is_file():
            raise ValueError("lock the tuning selection before generating verification candidates")
        lock = json.loads(selection.read_text())
        if (
            lock["plan"] != cfg.model_dump()
            or lock["candidate_implementation"] != file_hash(Path(__file__))
            or lock["recipe"] != recipe()
            or lock["cohort"] != index["fingerprint"]
        ):
            raise ValueError("candidate plan differs from the tuning lock")
    version = recipe()
    cv2.setNumThreads(1)
    for v in cfg.candidates:
        net = None
        for number, c in enumerate(cases, 1):
            sid = c["id"]
            dest = directory(base, version, v, sid)
            if not dest.exists():
                if net is None:
                    net = model_for(root, device, v)
                raw = oriented(root, pool[sid])
                view = comparison_image(raw)
                mask, route = calculate(raw, view, v, net)
                bg = background_region(np.asarray(view), mask)
                if mask is None:
                    mask = np.zeros(bg.shape, bool)
                with bundle(dest) as tmp:
                    Image.fromarray(mask).save(tmp / "mask.png")
                    Image.fromarray(bg).save(tmp / "bg.png")
                    (tmp / "meta.json").write_text(
                        canonical(
                            {
                                "id": sid,
                                "raw": c["raw_sha256"],
                                "cohort": index["fingerprint"],
                                "config": v.model_dump(),
                                "device": device,
                                "route": route,
                                "pixels": int(mask.sum()),
                                "files": {k: file_hash(tmp / k) for k in ("mask.png", "bg.png")},
                            }
                        )
                    )
            _, existing = checked(base, version, v, c, index["fingerprint"])
            if existing["device"] != device:
                raise ValueError(
                    f"cached candidate {v.name} for {sid} requires its original device {existing['device']}"
                )
            if number % 10 == 0:
                print(f"{v.name} {role} {number}/{len(cases)}", file=sys.stderr, flush=True)
        del net
    return {"cases": len(cases), "candidates": len(cfg.candidates)}
