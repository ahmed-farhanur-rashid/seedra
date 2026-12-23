"""Explicit sequential experiment suites, previews and checkpoint-aware restart."""

import json
import sys
import time
from collections import defaultdict

from filelock import FileLock
from pydantic import Field, PositiveInt, model_validator

from ..config import Options, Token, load, read_yaml, resolve
from ..schema import confined, fingerprint
from . import runs
from .engine import train
from .search import Search


class Comparison(Options):
    encoder: Token
    variant: Token
    view: Token
    size: PositiveInt
    background_descriptors: bool = False
    remove: list[str] = Field(default_factory=list)

    def apply(self, base, seed):
        values = base.model_dump()
        values["data"].update(view=self.view, size=self.size)
        values["model"].update(name=self.encoder, variant=self.variant)
        if "background_descriptors" in self.model_fields_set:
            values["data"]["background_descriptors"] = self.background_descriptors
        if "remove" in self.model_fields_set:
            values["model"]["remove"] = self.remove
        values["training"]["seed"] = seed
        return resolve(values)


class Confirmation(Options):
    labels: list[Token] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_seeds_when_active(self):
        if self.labels and not self.seeds:
            raise ValueError("confirmation labels require at least one seed")
        return self


class Experiments(Options):
    max_runs: PositiveInt
    available_max_runs: PositiveInt
    max_seconds: PositiveInt
    staged: dict[Token, dict[Token, Comparison]]
    confirmation: Confirmation = Field(default_factory=Confirmation)
    available: dict[Token, dict[Token, Comparison | Token]]
    search: Search

    def rows(self, base, menu):
        seed = base.training.seed
        core = {}
        rows = []
        for stage, group in self.staged.items():
            if stage == "confirmation" or not group:
                raise ValueError("invalid staged group")
            for label, comparison in group.items():
                if label in core:
                    raise ValueError(f"duplicate comparison label {label}")
                core[label] = comparison
                rows.append((label, stage, comparison, seed))

        def reference(label):
            if label not in core:
                raise ValueError(f"unknown comparison {label}")
            return core[label]

        for label in self.confirmation.labels:
            for repeat in self.confirmation.seeds:
                rows.append((label, "confirmation", reference(label), repeat))
        choices = []
        for stage, group in self.available.items():
            for label, entry in group.items():
                comparison = reference(entry) if isinstance(entry, str) else entry
                choices.append((label, stage, comparison, seed))
        if len(rows) > self.max_runs or len(choices) > self.available_max_runs:
            raise ValueError("matrix exceeds run cap")
        if len({label for label, *_ in choices}) != len(choices):
            raise ValueError("duplicate menu label")
        if menu not in {"staged", "available"}:
            raise ValueError("unknown experiment menu")
        resolved = []
        seen = set()
        selected = rows if menu == "staged" else choices
        for label, stage, comparison, run_seed in selected:
            cfg = comparison.apply(base, run_seed)
            key = fingerprint(cfg.model_dump())
            if key in seen:
                raise ValueError("duplicate matrix identity")
            seen.add(key)
            resolved.append((label, stage, cfg))
        return resolved


def experiments(root):
    return Experiments.model_validate(read_yaml(root, "configs/experiments.yaml"))


def status(root):
    entries = []
    for path in sorted(confined(root, "outputs/runs").glob("*/metadata.json")):
        run, meta, cfg = runs.get(root, path.parent.name)
        state = (
            json.loads((run / "state.json").read_text())
            if (run / "state.json").exists()
            else {"status": "created"}
        )
        hist = (
            json.loads((run / "history.json").read_text())
            if (run / "history.json").exists()
            else []
        )
        entries.append(
            {
                "id": meta["id"],
                "model": cfg.model.name,
                "view": cfg.data.view,
                "seed": cfg.training.seed,
                "epochs": len(hist),
                "status": state["status"],
                "fingerprint": meta["fingerprint"],
                "resumable": state["status"] in {"running", "interrupted", "failed"}
                and confined(root, meta["checkpoints"]["last"]).is_file(),
            }
        )
    return entries


def matrix(
    root,
    menu="staged",
    execute=False,
    allow_weights=False,
    stage=None,
    labels=(),
    exclude_completed=False,
):
    spec = experiments(root)
    jobs = []
    for label, group, cfg in spec.rows(load(root), menu):
        if (stage and group != stage) or (labels and label not in labels):
            continue
        if execute and group == "confirmation" and stage != "confirmation":
            raise ValueError("conditional repeats require explicit --stage confirmation")
        preview = train(root, cfg, dry=True)
        jobs.append(
            (
                cfg,
                dict(
                    preview,
                    label=label,
                    stage=group,
                    seed=cfg.training.seed,
                    model=cfg.model.name,
                    variant=cfg.model.variant,
                    view=cfg.data.view,
                    batch=cfg.training.batch,
                    resolution=cfg.data.size,
                    conditional=group == "confirmation",
                    configuration=cfg.model_dump(),
                ),
            )
        )
    if not jobs or set(labels) - {p["label"] for _, p in jobs}:
        raise ValueError("no matching suite entries for requested stage or labels")
    if not execute:
        completed = (
            {r["fingerprint"] for r in status(root) if r["status"] == "completed"}
            if exclude_completed
            else set()
        )
        planned = [p for _, p in jobs if p["fingerprint"] not in completed]
        return {
            "max_seconds": spec.max_seconds,
            "full_training_runs": len(planned),
            "optimization_trials": 0,
            "skipped_completed": len(jobs) - len(planned),
            "runs": planned,
        }
    lockdir = confined(root, "outputs/suites")
    lockdir.mkdir(parents=True, exist_ok=True)
    results = []
    with FileLock(
        str(lockdir / (fingerprint(spec.model_dump(exclude_unset=True)) + ".lock")), timeout=0
    ):
        existing = defaultdict(list)
        for r in status(root):
            existing[r["fingerprint"]].append(r)
        deadline = time.monotonic() + spec.max_seconds
        for i, (cfg, preview) in enumerate(jobs, 1):
            print(
                f"{i}/{len(jobs)} {preview['label']} seed {cfg.training.seed}",
                file=sys.stderr,
                flush=True,
            )
            matches = existing[preview["fingerprint"]]
            done = next((r for r in matches if r["status"] == "completed"), None)
            if done:
                results.append({"id": done["id"], "status": "already completed"})
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("matrix time cap reached")
            resume = next((r["id"] for r in reversed(matches) if r["resumable"]), None)
            results.append(
                train(
                    root,
                    cfg,
                    resume=resume,
                    allow_weights=allow_weights,
                    deadline=deadline,
                    context={
                        "stage": preview["stage"],
                        "row": f"{i}/{len(jobs)}",
                        "label": preview["label"],
                    },
                )
            )
    return results
