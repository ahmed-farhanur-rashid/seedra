"""Focused unit tests for opt-in SEEDRA-v3 (Swin-Tiny + Supervised Convex Evidence + EMA)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from seedra.models.revised_seedra import (
    CONTROL_MODEL_SPECS,
    MODEL_KEYS,
    SUPERVISED_EVIDENCE_READOUT_REVISION,
    RgbModel,
    get_model_spec,
    readout_revision_for,
)

ROOT = Path(__file__).resolve().parents[1]

_SPEC = importlib.util.spec_from_file_location(
    "seedra_v3_swin", ROOT / "scripts/studies/seedra_v3_swin.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_V3 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _V3
_SPEC.loader.exec_module(_V3)


def test_seedra_swin_v3_opt_in_and_gate_init() -> None:
    """seedra_swin_v3 stays opt-in without disturbing default 8-model queue or controls."""
    assert "seedra_swin_v3" not in MODEL_KEYS
    assert [s.key for s in CONTROL_MODEL_SPECS] == ["convnext_tiny_mask"]
    with pytest.raises(ValueError):
        get_model_spec("seedra_swin_v3")

    spec = get_model_spec("seedra_swin_v3", include_controls=True)
    assert spec.encoder_key == "swin_tiny_patch4_window7_224"
    assert spec.supervised_evidence is True
    assert readout_revision_for(spec) == SUPERVISED_EVIDENCE_READOUT_REVISION

    cfg = _V3._v3_config(ROOT, spec, seed=42, device="cpu", precision="fp32")
    model = RgbModel(cfg, spec, allow_weights=False, restore=True, root=ROOT).eval()
    assert model.cam_layout["format"] == "NHWC"
    assert model.readout is not None
    gates = model.readout.effective_residual_gates()
    for val in gates.values():
        assert val is not None and abs(val - 0.35) < 1e-4

    # Verify ModelEMA tracks updates & round-trips cleanly
    ema = _V3.ModelEMA(model, decay=0.995)
    with torch.no_grad():
        for p in model.readout.base_heads.parameters():
            p.add_(1.0)
    ema.update(model)
    sd_ema = ema.export_model_state(model)
    assert ema.updates == 1
    assert set(sd_ema.keys()) == set(model.state_dict().keys())
