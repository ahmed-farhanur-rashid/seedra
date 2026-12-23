# SEEDRA

SEEDRA studies whether local defects, seed structure and color help a single network predict three recorded attributes from an RGB photograph. The research team collected the primary images. Each prediction combines the recorded source category, crop and visible condition.

**Study status · 22 December 2026**  The dataset audit and preprocessing studies are complete. Both independent preprocessing checks missed a geometric requirement. The team authorized classification research with those limitations. Neural classification results are pending.

| Question | Where to look |
|---|---|
| What did the early controls and segmentation candidates score? | [Early experiments](results/early-experiments/) |
| Why use these views, resolutions and models? What did the pilot show? | [Evidence and design choices](docs/evidence.md) |
| How do we go from a photograph to eight class probabilities? | [Methods and equations](docs/methodology.md) |
| Which runs answer which questions? | [Experiments and controls](docs/experiments.md) |
| How do I reproduce a run or resume an interrupted job? | [Runbook](docs/runbook.md) |

![SEEDRA architecture](docs/figures/03-seedra.svg)

## Data and scope

Of 5,190 files, 5,050 were eligible after quarantine. The group-aware split assigns 3,787 images to training, 505 to validation and 758 to confirmatory evaluation. The [aggregate counts](docs/classification_v2.json) are public-facing. The primary images, specimen-level records, annotations and checkpoints remain private.

A source prediction concerns the supplied dataset label. Agricultural certification, viability and performance under other capture conditions require separate evidence.

## Reproduction

Python 3.12 runs the entry points under [scripts](scripts/). Edit [the shared recipe](configs/study.yaml) for one run or the entire study. [The comparison plan](configs/experiments.yaml) defines the scheduled differences, repeats and optional search. [Segmentation](configs/segmentation.yaml) is frozen. [Source](src/) and [tests](tests/) contain the implementation and checks. The full workflow requires the private data and frozen evidence described in the runbook. The synthetic example there can run without the seed photographs.

Preview the current run and the first proposed stage without writing training artifacts.

```bash
python scripts/train.py --dry-run
python scripts/run_experiments.py --stage proposed --label convnext_dino-A6-segmented-512 --dry-run
```

For a settings-only check without private data, use `python scripts/train.py --show-config`.

The [seven diagrams](docs/methodology.md#figures) have editable SVGs and one Python generator. Check the upstream weight terms before fetching a model.
