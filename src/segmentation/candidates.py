"""Independent parameterized prediction artifacts, sharing the historical comparison grid."""

import json
import sys
from inspect import getsource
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
from . import routing
from .cohort import cohort, comparison_image, oriented
from .methods import METHODS, SamPredictor, background_region, components, predict


class Candidate(Options):
    name: Token
    model: Literal["small", "large", "cascade"]
    prompt: Literal["point_grid", "localization", "retain", "joint", "individual"]
    fallback: Literal["abstain", "validated_proposal"] = "abstain"
    agreement: float = Field(default=0.25, ge=0.25, le=1)
    min_proposal_recall: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def valid_prompt_options(self):
        if self.model == "cascade":
            if (
                self.prompt == "point_grid"
                or self.fallback != "validated_proposal"
                or self.agreement != 0.25
                or self.min_proposal_recall != 0
            ):
                raise ValueError(
                    "cascade requires the default localized refinement and classical fallback"
                )
        elif self.prompt not in ("point_grid", "localization"):
            raise ValueError("component strategies require the Small-first cascade")
        if self.prompt == "point_grid" and (
            self.fallback != "abstain" or self.agreement != 0.25 or self.min_proposal_recall
        ):
            raise ValueError("proposal filters and fallback require localization prompting")
        return self


class Criteria(Options):
    min_iou: float = Field(default=0.90, ge=0, le=1)
    min_dice: float = Field(default=0.94, ge=0, le=1)
    min_crop_containment: float = Field(default=0.95, ge=0, le=1)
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
    if cfg.model == "cascade":
        return routing.Cascade(lambda: SamPredictor(root, device), lambda: Large(root, device))
    return (Large if cfg.model == "large" else SamPredictor)(root, device)


def calculate(raw, view, cfg, net):
    if cfg.model == "cascade":
        return routing.Frame(view, routing.localize(raw, view), net).run(cfg.prompt)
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


def implementation():
    return fingerprint([file_hash(Path(__file__)), file_hash(Path(routing.__file__))])


def inference_id(cfg):
    if cfg.model == "cascade":
        return implementation()
    # The seven historical candidates predate separate inference and scoring
    # identities. Their model loading and single-network decisions are unchanged.
    active = fingerprint([getsource(f) for f in (Large, model_for, calculate)])
    if active == "8bd7ad0dc3b0e12c733e5fca81c21bb032093edaf306d4d23db603a674df2cc6":
        return "7d9797e6ddd6c0299d562365808e8cc0ada07bf7682680fab5b49a1fb933e5bd"
    return active


def directory(base, recipe, cfg, sid):
    identity = fingerprint([recipe, cfg.model_dump(), inference_id(cfg), pins()])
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
    if cfg.model == "cascade" and meta.get("inference_id") != inference_id(cfg):
        raise ValueError("cascade provenance mismatch")
    return dest, meta


def publish(dest, c, index, v, device, mask, bg, route, **extra):
    if mask is None:
        mask = np.zeros(bg.shape, bool)
    with bundle(dest) as tmp:
        Image.fromarray(mask).save(tmp / "mask.png")
        Image.fromarray(bg).save(tmp / "bg.png")
        (tmp / "meta.json").write_text(
            canonical(
                {
                    "id": c["id"],
                    "raw": c["raw_sha256"],
                    "cohort": index["fingerprint"],
                    "config": v.model_dump(),
                    "device": device,
                    "route": route,
                    "pixels": int(mask.sum()),
                    "files": {k: file_hash(tmp / k) for k in ("mask.png", "bg.png")},
                    **extra,
                }
            )
        )


def cached_refinements(base, version, plan, c, cohort_id, device):
    """An abstaining candidate yields the exact accepted mask or an explicit rejection."""
    from .benchmark import read_mask

    masks, parents = {}, {}
    for v in plan.candidates:
        if (
            v.model not in ("small", "large")
            or v.prompt != "localization"
            or v.agreement != 0.25
            or v.min_proposal_recall
            or v.fallback != "abstain"
        ):
            continue
        path, meta = checked(base, version, v, c, cohort_id)
        if meta["device"] != device:
            raise ValueError("parent inference device differs")
        mask = read_mask(path / "mask.png")
        if int(mask.sum()) != meta["pixels"] or (meta["route"] == "refined") != bool(mask.any()):
            raise ValueError("inconsistent refinement cache")
        masks[v.model] = mask if mask.any() else None
        parents[v.name] = {"directory": path.parent.name, "meta": fingerprint(meta)}
    return masks, parents


def generate_cascades(root, pool, index, base, version, cfg, cases, device):
    from .benchmark import checked_prediction, read_mask

    variants = [v for v in cfg.candidates if v.model == "cascade"]
    if not variants:
        return
    nets = model_for(root, device, variants[0])
    for n, c in enumerate(cases, 1):
        sid = c["id"]
        missing = [v for v in variants if not directory(base, version, v, sid).exists()]
        if missing:
            original = base / "predictions" / version / sid
            meta = checked_prediction(original, c["raw_sha256"])
            if meta["id"] != sid or meta["cohort"] != index["fingerprint"]:
                raise ValueError("wrong classical proposal provenance")
            primary = None
            for key in ("lab", "sobel"):
                primary = components(read_mask(original / (key + ".png")))
                if primary is not None:
                    break
            cached, parents = cached_refinements(
                base, version, cfg, c, index["fingerprint"], device
            )
            raw = oriented(root, pool[sid])
            view = comparison_image(raw)
            if list(view.size) != meta["size"]:
                raise ValueError("proposal grid differs")
            frame = routing.Frame(view, primary, nets, cached)
            previous = None
            for v in missing:
                mask, route = frame.run(v.prompt)
                if previous is None or mask is not previous[0]:
                    previous = (mask, background_region(np.asarray(view), mask))
                publish(
                    directory(base, version, v, sid),
                    c,
                    index,
                    v,
                    device,
                    mask,
                    previous[1],
                    route,
                    inference_id=inference_id(v),
                    parents=parents,
                    source_meta=fingerprint(meta),
                )
        for v in variants:
            _, info = checked(base, version, v, c, index["fingerprint"])
            if info["device"] != device:
                raise ValueError("cached cascade device differs")
        if n % 10 == 0:
            print(f"cascade {n}/{len(cases)}", file=sys.stderr, flush=True)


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
            or lock["candidate_implementation"] != implementation()
            or lock["recipe"] != recipe()
            or lock["cohort"] != index["fingerprint"]
        ):
            raise ValueError("candidate plan differs from the tuning lock")
    version = recipe()
    cv2.setNumThreads(1)
    for v in cfg.candidates:
        if v.model == "cascade":
            continue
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
                publish(dest, c, index, v, device, mask, bg, route)
            _, existing = checked(base, version, v, c, index["fingerprint"])
            if existing["device"] != device:
                raise ValueError(
                    f"cached candidate {v.name} for {sid} requires its original device {existing['device']}"
                )
            if number % 10 == 0:
                print(f"{v.name} {role} {number}/{len(cases)}", file=sys.stderr, flush=True)
        del net
    generate_cascades(root, pool, index, base, version, cfg, cases, device)
    return {"cases": len(cases), "candidates": len(cfg.candidates)}
