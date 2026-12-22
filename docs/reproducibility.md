# Reproducing the engineering checks

Python 3.12.16, torch 2.12.0+cu130, torchvision 0.27.0+cu130 and timm 1.0.30 were exercised locally. Direct dependency versions are pinned and uv.lock resolves their transitive dependencies for the target platform. The local RTX 5070 Ti has compute capability 12.0. Normal tests run on CPU. GPU access requires a working host driver and device visibility.

## Python scripts and tests

Use the shared environment at the SEEDRA repository root. After a move, see the [editable install repair](production.md#relocating-the-checkout).

```bash
uv lock --check --offline
python scripts/train.py --help
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m pytest -q
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
smoke_parent=$(mktemp -d)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python scripts/synthetic_smoke.py "$smoke_parent/project"
```

The synthetic project contains five distinct PNGs per canonical class. The script exercises the Python entry points and leaves checkpoints and reports under the temporary project for inspection. Direct validation writes a fresh directory. Authorized final reports reuse one directory per recorded access. The example below reuses that temporary project and its single completed run.

```bash
smoke_root="$smoke_parent/project"
rid=$(basename "$smoke_root"/outputs/runs/*)
python scripts/audit_dataset.py audit --root "$smoke_root" --dry-run
python scripts/train.py --root "$smoke_root" --dry-run
OMP_NUM_THREADS=2 python scripts/evaluate.py --root "$smoke_root" --run-id "$rid" --image "$smoke_root/data/raw/licensed/kumra/good/0.png"
OMP_NUM_THREADS=2 python scripts/evaluate.py --root "$smoke_root" --run-id "$rid" --partition val
python scripts/analyze_results.py classical --root "$smoke_root" --kind color
```

For comparison, pass one or more root-relative evaluation directories to each of `python scripts/analyze_results.py compare --root ROOT --left ... --right ...`. Each side must represent one model configuration with one verified best-checkpoint validation evaluation per common training seed. Optional CNN error sheets use `python scripts/analyze_results.py errors --root ROOT --run-id ID --limit 8 --cam`. Scans inspect at most eight times the output limit. Unsupported attribution layers fail explicitly.

The native study has a separate ordered manual runbook. [Preprocessing and experiments](production.md)

For single-run recovery preview use `python scripts/resume.py --root "$smoke_root" --run-id "$rid" --dry-run` on an interrupted run. Completed runs are immutable. Additional operations are listed by `python scripts/analyze_results.py --help`. For the frozen production study use the [manual sequence](production.md).

## Primary-data dry runs

```bash
python scripts/audit_dataset.py audit --root . --dry-run --exact-bytes
python scripts/audit_dataset.py migration --root . --dry-run
```

The migration preview shows the expected receipt. The manual migration operation reconciles every original source digest, preserves the original metadata, then publishes the verified location under the manifest version. The frozen primary assignments are already present. [Current inventory and execution procedure](production.md)

## Checkpoint and data identity

Every data version gets a source snapshot and derived CSV under data/manifests. Split JSON is authoritative and stores assignment, protocol, seed, achieved supports and fingerprint. CSV is its interoperability export. Raw hashes are checked during cache construction. Readers check manifest and split identities, with hard-pinned primary split and holdout fingerprints. Resume additionally checks the full resolved configuration, package source fingerprint, recorded runtime library versions, encoder ID and label mapping. Changing the execution seed always produces a different experiment fingerprint. Each execution has a fresh random suffix.

Evaluation reconstructs the saved model with strict state loading, input/label contracts, inference-library versions and the active prediction code fingerprint. Unrelated files and comments leave evaluation compatibility intact. Run provenance retains the complete source digest and source snapshot.

The model and report trees share the run ID. Metadata records environment, revision when available, tracked diff and untracked-file digest for a Git checkout, task mapping, execution settings, relative checkpoint paths and creation time. Checkpoint roles and SHA-256 digests live in the run's artifact index. best.pt contains model state, identity and selected epoch. last.pt also contains AdamW state, optional scheduler state, Python/NumPy/PyTorch RNG state and history. FP32 and BF16 require no scaler. Restricted weights-only deserialization and strict state loading are mandatory. Use checkpoints generated within the study's trusted artifact storage.

Atomic replacement of last.pt commits an epoch. A pending digest allows recovery if the process stops before the history and best-checkpoint index are published. A per-run writer lock excludes concurrent trainers. Resume uses the exact same resolved experiment and `python scripts/resume.py --run-id ID`. Only an interrupted or failed run with a complete last checkpoint can continue. A job stopped before its first epoch checkpoint must start a new execution. Training history records LR, wall time, loss, accuracy, F1 and sample-level mask fallbacks. Worker generators are reseeded by epoch. Deterministic CPU epoch resume was verified with two loader workers against uninterrupted training. Different hardware, thread settings and kernels can change floating point results.

## Bounded CUDA check

This command runs exactly one optimizer step on a synthetic batch of two 224-pixel images for each of two standard architectures. It exits on an unavailable device or unsupported BF16. The timeout includes startup and warmup.

```bash
timeout -k 5s 180s env OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/gpu_smoke.py
```

The test partition guard and expensive experiment flags are reserved for separately approved research. No model download is needed for any command above.
