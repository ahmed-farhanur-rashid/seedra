# SEEDRA script and package migration

The Python distribution and import name are `seedra`. Setuptools maps the package to the existing `src/` directory so that the locked scientific modules retain their exact files and locations. The project exports no console entry point. Run the [stage commands](production.md) with Python. Archived study reports and their references to earlier commands are historical evidence.

## Identities recorded on 15 December 2026

The parent is Git revision `a03a127adbd7889bfca310c56406e6707693471e`. Each tree digest uses the trainer's SHA-256 of canonical JSON mapping relative Python paths to their SHA-256 file hashes. The script digest describes the manual entry points separately. The trainer still requires the exact training identity for resumption. The new source digest creates new training fingerprints. Do not copy a fingerprint onto a previous run. There were no existing classification runs in `outputs/runs/` at migration.

| Identity | SHA-256 |
|---|---|
| Parent training source | `27040bfff6c080b023faffc4eef2302f68b609b8660830483fb8f3b3e0ca392f` |
| Migrated training source | `6529113ab9c215241aa9e8337936523e07ded6e84800d12b7d6fe0ca9a8f9322` |
| Migrated scripts | `ecff6ba112fea5eda3e4d3a4931d0963885dcd7232f162e262e032253b6126c0` |
| A0 native prediction implementation, unchanged | `cb44bd96a9babee84137da937222c349e4c543771f1d1284f5547450a9a6991c` |
| A6 native prediction implementation, unchanged | `abaf9848315e36d2a99ec9159a5ed0fc1fa9a0935ed101f57a44d6782d779322` |
| Classification partition, unchanged | `23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7` |
| Canonical research_v2 decision, unchanged | `81a280068703ad73dde0206a428f1fe9f35f5f765558883d510fe619080c7da9` |
| Production freeze preview, unchanged | `8c50df9df06184548680c5e14962b2b2b6b93d593d39c9bc101261db6f545e9c` |

Reproduce the tree digests from the checkout with the following read-only check.

```bash
python - <<'PY'
from pathlib import Path
from seedra.schema import file_hash, fingerprint
for folder in (Path("src"), Path("scripts")):
    print(folder, fingerprint({p.relative_to(folder).as_posix(): file_hash(p)
                               for p in folder.rglob("*.py")}))
PY
```

The historical UUIDv5 scheme string is a verbatim extract of `sample_id_scheme` in `data/manifests/primary_v1/metadata.json`. The package preserves that one field as a [frozen record](../src/data/records/sample_id_scheme_v1.txt) including a trailing newline. The reader checks its SHA-256 before use. Changing the name inside this field would rekey every sample. A metadata-only regression test reproduces all 5,190 IDs without opening photographs. New run snapshots include the record and the SAM weight manifest.

Neither the architecture record nor the production authorization needed a new decision. The original selection, implementation and evidence hashes still validate. The segmentation and box studies remain **FAIL**. During this audit the archived segmentation report differed by one working-directory line following relocation. Restoring the published version from `965c8e4` reproduced `98301936ee1fef04815bbd40290eb9b31263e32a1025095ad444f28f63820e5b`. The two original checksum inventories and study artifacts were left unchanged.

The shared environment received only the project editable distribution change. Both its package inventory excluding this project and the resolved dependency graph matched the pre-migration snapshot. The old editable launcher was removed. Use the [relocation procedure](production.md#relocating-the-checkout) only if the checkout moves again.

## Round 3 reporting migration, 22 December 2026

The reviewed baseline is `5be3a4c8cda33678752c50913af8a5080ffe816d`. The [original architecture record](../configs/production/seedra_v1.json) is retained byte-for-byte. The [current record](../configs/production/seedra_v2.json) pins the revised exporter and native A6 prediction ABI. The architecture, encoder registry, preset, weight pins and training objective are unchanged. The version number identifies the reporting contract.

| Identity | Reviewed | Current |
|---|---|---|
| Architecture record, file SHA-256 | `fd163d249c2cc8af8e588e0f186efa381d6e0168324e55b070b7896e018f846f` | `b55d6ef6c80168473589e7b7c2ad19b07c7a6792d52f6758a986c947c06e0bd1` |
| Classifier | `b236724a332c09f103f94d0f428abb72d844c97a5cb2569a905a1ce0db4d4db2` | `3701a73c92fa1e59eaa261e814eff00fac0a0029edef8a2850d8c213b40eff1e` |
| Default prediction ABI | `a2b2f2fb77e0e94bf9f1fbddbdb36d8a929075164a2b9630433e3f45a5418115` | `9c436babc526c51ed599aee03f011e80a6f24e28cd7c90fc62c9bd2ec3e1d469` |
| Native A0 prediction ABI | `cb44bd96a9babee84137da937222c349e4c543771f1d1284f5547450a9a6991c` | `2608e7cc690f30a2da87b7809c9e6dd1322c2ad8714b3b0b144a24a81d08cd42` |
| Native A6 prediction ABI | `abaf9848315e36d2a99ec9159a5ed0fc1fa9a0935ed101f57a44d6782d779322` | `b6431ad742d5f9239a4547f4c577dba56d30821a02bf1c3da018621929570829` |
| Training source tree | `6529113ab9c215241aa9e8337936523e07ded6e84800d12b7d6fe0ca9a8f9322` | `59f6077d3c8ca4b76b40d4384da438498ad6b0636f71129002cd377160f4880c` |
| Script tree | `ecff6ba112fea5eda3e4d3a4931d0963885dcd7232f162e262e032253b6126c0` | `7173fa6daa4d62b8c0f3f8d8cfc8f3b0af1e03e538391e20507691451bf8490a` |

The new `canonical_named_logits_v2_paired_marginals` contract retains the positive scalar and adds `marginal_pairs` in [zero, one] order. The ABI also includes the dataset loader, which now carries the exact checkpoint role and access event to staging. The identity change is intentional. Never relabel archived predictions or resume older studies under this identity. Original classification and research authorization fingerprints above remain current. Both scientific decisions remain FAIL.

The first final access seals the registered family and analysis choices. Keep legacy ledgers for inspection. They cannot establish prospective policy. Comparison and calibration share a validation receipt reader. Final recovery requires the recorded access, bound fit if applicable, complete staged payload and matching hashes. See the [manual workflow](production.md) for exact commands.

### Audit status

On 22 December 2026, CPU regression checks covered the four Round 3 repairs. Across the suite and targeted reruns, 172 distinct tests passed. The SQLite wrapper test was excluded because it starts Optuna. Spawned-worker recovery tests required a host retry after a sandbox stall. No production inference or fitting was performed. The earlier counts above and in prior handovers describe their respective revisions. Actual storage, development shortcuts, loader throughput, deterministic CUDA BF16 behavior and a bounded development checkpoint replay remain manual checks before affected fits.
