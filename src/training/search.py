"""Budgeted optional Optuna studies using the ordinary trainer and checkpoint lifecycle."""

import json
import time

import yaml
from filelock import FileLock
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from ..config import Config, Options, Token
from ..schema import confined, publish_json
from .engine import train
from .runs import atomic


class Search(Options):
    name: Token
    trials: PositiveInt
    epochs: PositiveInt
    gpu_hours: PositiveFloat
    seed: int = 42
    startup: int = Field(3, ge=0)
    warmup: int = Field(2, ge=0)
    ranges: dict[str, tuple[float, float]]

    @model_validator(mode="after")
    def bounds(self):
        keys = {"backbone_lr", "lr", "weight_decay", "dropout", "label_smoothing"}
        if set(self.ranges) != keys:
            raise ValueError("provide all five named search ranges")
        for key, (lo, hi) in self.ranges.items():
            if (
                not 0 <= lo < hi
                or (key in ("lr", "backbone_lr", "weight_decay") and lo <= 0)
                or (key in ("dropout", "label_smoothing") and hi >= 1)
            ):
                raise ValueError(f"invalid range for {key}")
        return self


def study(root, cfg, spec_path, dry, allow_weights=False):
    spec = Search.model_validate(
        yaml.safe_load(confined(root, spec_path).read_text()), strict=False
    )
    if cfg.training.device != "cuda":
        raise ValueError("GPU-hour study requires an explicit CUDA configuration")
    original = train(root, cfg, dry=True)
    plan = {
        "base": original["fingerprint"],
        "configuration": cfg.model_dump(),
        "search": spec.model_dump(),
        "objective": "selection-validation joint macro F1",
    }
    if dry:
        return dict(plan, full_training_runs=0, optimization_trials=spec.trials)
    if original.get("native_cache") == "pending_manual_preprocessing":
        raise ValueError(
            "complete and verify the native preprocessing cache before starting a study"
        )
    try:
        import optuna
    except ImportError as exc:
        raise ValueError("install the optional Optuna dependency before executing a study") from exc
    dest = confined(root, "outputs/studies/" + spec.name + "-" + cfg.model.name)
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest / "study.lock"), timeout=0):
        publish_json(dest / "protocol.json", plan)
        storage = "sqlite:///" + str(dest / "study.sqlite3")
        sampler = optuna.samplers.TPESampler(seed=spec.seed, n_startup_trials=spec.startup)
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=spec.startup, n_warmup_steps=spec.warmup
        )
        st = optuna.create_study(
            storage=storage,
            study_name=spec.name,
            load_if_exists=True,
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
        )
        # Exclusive writer. A process killed inside a trial leaves an orphan RUNNING row.
        for old in st.trials:
            if old.state == optuna.trial.TrialState.RUNNING:
                st.tell(old.number, state=optuna.trial.TrialState.FAIL)
        spent = sum(t.duration.total_seconds() for t in st.trials if t.duration)
        remaining = spec.gpu_hours * 3600 - spent
        deadline = time.monotonic() + remaining

        def run_trial(trial):
            params = cfg.model_dump()
            params["training"].update(epochs=spec.epochs, seed=(spec.seed + trial.number) % 2**32)
            for key, (lo, hi) in spec.ranges.items():
                field = (
                    "baseline_dropout" if key == "dropout" and cfg.model.variant == "A0" else key
                )
                params["model" if key == "dropout" else "training"][field] = trial.suggest_float(
                    key, lo, hi, log=key in ("lr", "backbone_lr", "weight_decay")
                )
            trial_cfg = Config.model_validate(params)

            def recorded(epoch, score, rid):
                trial.set_user_attr("run_id", rid)
                trial.report(score, epoch)
                return trial.should_prune()

            result = train(
                root, trial_cfg, allow_weights=allow_weights, deadline=deadline, on_epoch=recorded
            )
            if result["status"] == "pruned":
                raise optuna.TrialPruned()
            history = json.loads(
                (root / "outputs/runs" / result["id"] / "history.json").read_text()
            )
            return max(r["val"]["macro_f1"] for r in history)

        while len(st.trials) < spec.trials and time.monotonic() < deadline:
            # A sampler per trial makes seeded suggestions independent of process restarts.
            st.sampler = optuna.samplers.TPESampler(
                seed=spec.seed + len(st.trials), n_startup_trials=spec.startup
            )
            st.optimize(
                run_trial, n_trials=1, timeout=deadline - time.monotonic(), catch=(TimeoutError,)
            )
        done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not done:
            return {"study": str(dest), "trials": len(st.trials), "completed": 0}
        best = st.best_trial
        selected = cfg.model_dump()
        for k, v in best.params.items():
            field = "baseline_dropout" if k == "dropout" and cfg.model.variant == "A0" else k
            selected["model" if k == "dropout" else "training"][field] = v
        with atomic(dest / "best.yaml") as tmp:
            tmp.write_text(yaml.safe_dump(selected))
        return {
            "study": str(dest),
            "best_trial": best.number,
            "validation_macro_f1": best.value,
            "full_training_config": str((dest / "best.yaml").relative_to(root)),
        }
