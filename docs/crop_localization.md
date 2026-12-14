# Conservative crop localization and proposed box study

14 December 2026 · `proposal_union_v1` · Fresh validation pending approval

**The original independent verification remains FAIL.** The locked segmentation method passed seven criteria and failed minimum crop containment. The new crop policy uses those results as development evidence. No fresh cases have been selected, viewed or scored. The production freeze and cache reader still require the original passing receipt and remain blocked.

## What changed

[Crop implementation](../src/crop/localization.py) · [Original decision](segmentation_verification.md) · [Machine-readable regression](../outputs/reports/proposal_union_v1/regression-70e69b36f4f5c4e9/summary.json) · [200 paired cases](../outputs/reports/proposal_union_v1/regression-70e69b36f4f5c4e9/cases.csv) · [Proposal](../outputs/reports/proposal_union_v1/proposal-77c91df10c8f1331.json)

Use the same validated classical primary proposal as the frozen cascade. The first choice is the CIELAB component, with the original Sobel component as backup. For crop geometry only, take its Boolean union with the final `fragment_individual` mask. Project this support by nearest neighbor to the oriented native dimensions before computing the tight bounding rectangle. Expand all sides by the ceiling of 10% of its longer side and clip to the photograph. Missing localization retains the full frame with an explicit reason. An empty final mask also retains the existing full-frame failure behavior.

The in-memory renderer calls the original native implementation for the full-resolution sRGB pixels, foreground mask, conservative background, region supports and descriptors. It replaces only the two RGB rectangles when necessary. The cropped view contains the original pixels. The segmented view uses the same rectangle and paints all pixels outside the frozen foreground RGB 128. The original lossless PNG conventions and native pixel grid are retained. The union never enters segmentation, background sampling or SEEDRA descriptors. No production writer is enabled for this research version.

## Retrospective results

The earlier verification set informed this change. Its 120 cases cannot validate a new method independently. The original 80 tuning and 120 verification masks are reused only for a paired regression. The reference is projected from the comparison grid for native measurements. No new native pixel annotations were inferred.

| Historical cases | Grid | Minimum containment before → after | Mean area before → after | Fully contained after | Changed boxes | Fallbacks |
|---|---|---:|---:|---:|---:|---:|
| Tuning | Comparison | 100% → 100% | 9.0157% → 9.1998% | 80/80 | 45 | 0 |
| Tuning | Native | 100% → 100% | 8.9745% → 9.1478% | 80/80 | 45 | 0 |
| Verification | Comparison | 70.1438% → 98.0722% | 10.7343% → 11.0977% | 119/120 | 80 | 0 |
| Verification | Native | 69.9974% → 97.9290% | 10.6811% → 11.0453% | 119/120 | 80 | 0 |

The comparison-grid results reproduce the independent audit. Integer projection and padding at native resolution give slightly different fractions. Mean area is the unweighted mean of rectangle area divided by image area. No new rectangle was smaller than its historical rectangle. All 200 primary proposals used CIELAB. All 200 new native rectangles retained at least 95% of the projected reference. This is a regression observation only.

- **05da22a2** had a native box of `[814,192,2309,2754)` and now has `[809,187,3208,2763)`, with exclusive right and bottom edges. Containment increased from 69.9974% to 100%. Area grew from 31.41% to 50.68%. The wider cropped view contains the second piece. Foreground recall is still 57.6210%. The segmented view still suppresses the missed tissue.
- **8b7e60cb** still loses part of the pale tip. Both policies give the same native box and retain 97.9290%. The new geometry cannot ensure complete tissue coverage when both inputs miss the same extremity.

The replay verified both original report hashes, the live recipe and implementation, all human reference fingerprints, both prediction-plane checksums and original crop results. It matched each archived classical proposal to the live localizer, re-derived the background tiles, and matched every segmentation metric to the archived per-image values. Verification IoU remains 0.976123, Dice 0.987206, precision 0.984671, recall 0.991292 and boundary F1 0.942151. Contaminated images remain 0/120 and usable backgrounds remain 120/120.

## Independent box protocol for approval

**Proposed study** `independent_box_v1`. The proposal binds the historical selection and verification lock hashes, split, excluded cohort, annotation code, frozen candidate, new crop implementation, sample design and scoring rules. Approving this study permits the 64-case crop validation workflow only. It cannot authorize production.

1. Use the development validation partition only. Exclude all groups represented by the prior 200 cases and the three known challenge examples. Use one image per fresh near-duplicate group. No confirmatory photographs, predictions, masks or quality signals enter sampling. Class labels stratify selection only.
2. Take eight distinct groups per joint class. With seed 20261214, order by SHA-256 of canonical JSON arrays containing protocol, seed, frozen split, domain and identifier. Domains are `group`, `representative` and `queue`. Select the first representative within each group and then the first eight eligible representatives per class. Fail if eight cannot be obtained. Never replace a difficult or skipped case. Publish the assignment atomically before review.
3. Display the oriented original only, with no method, predicted boxes, segmentation, class or algorithm controls. The reviewer enters a name and drags one tight axis-aligned rectangle enclosing every visible tissue piece, including detached fragments and damage. Include gaps between pieces inside that single box. Exclude shadows, borders and unrelated objects. Add no padding. Zoom for fine tips. Skip uncertain items for later adjudication. Every case remains required.
4. Store integer native edges `[left, top, right, bottom]` with lower bounds rounded down and exclusive upper bounds rounded up. Reopening shows only the saved human box. Revisions retain parent hashes. Confirmed boxes survive restarts. Unconfirmed drawings are local to the open page. No pixel masks are requested.
5. At scoring, check all 64 human records, source identities and revision chains. Seal the references before CUDA inference starts. Score the exact frozen cascade with the new geometry. No intermediate scores, replacement IDs or further edits are permitted. A retry after an interrupted inference uses the same sealed boxes. Results and their digest publish together.
6. **Proposed independent crop decision** requires 64/64 complete box inclusions and zero localization fallbacks. With human edges H and crop edges C, require `C.left ≤ H.left`, `C.top ≤ H.top`, `C.right ≥ H.right` and `C.bottom ≥ H.bottom`. Equality counts. A one-pixel shortfall fails. Full-frame fallback is included in geometric statistics and counted separately so it cannot earn an automatic pass. Report area mean, median, 95th percentile and maximum plus containment and fallback counts and rates, overall and by joint class. Area is descriptive. No numerical area cutoff is proposed.
7. Keep historical FAIL, the seven historical segmentation-quality decisions, the new crop decision and production authorization separate. Strict box inclusion is a new endpoint. It does not regrade the original 95% foreground-area requirement. A box miss alone cannot quantify tissue loss. Even 64/64 successes would provide limited evidence on rare failures. Any future proposal to combine evidence for production needs separate explicit approval.

## Manual sequence

The first two commands below are safe to inspect or reproduce now. The proposal command reads the locked evidence without selecting cases. Regression uses only the old cohort and writes its own versioned reports.

```bash
cd /home/ahmed-farhanur-rashid/my-projects/hybrid-seed-net
.venv/bin/python scripts/crop_validation.py propose --root .
.venv/bin/python scripts/crop_validation.py regression --root .
```

**Stop for explicit approval of the sampling and box decision rules.** The proposed digest is `77c91df10c8f133187567b9c763618cff0feadbaf83919a6497dcc364ad84983`. Any different digest requires review of the changed proposal.

Only after approval, select and start review from the same checkout.

```bash
.venv/bin/python scripts/crop_validation.py select --root . \
  --approve-protocol 77c91df10c8f133187567b9c763618cff0feadbaf83919a6497dcc364ad84983
.venv/bin/python scripts/crop_validation.py review --root . --port 8766
```

Open [the local reviewer](http://127.0.0.1:8766). Drag to draw or replace, Shift-drag to pan, Z to undo, N to skip and Enter to confirm outside text controls. The case list reopens confirmed rectangles. After 64/64 confirmations and final human review, stop the reviewer. Scoring seals the records before prediction.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/crop_validation.py score --root .
```

Future records will be under `outputs/reports/proposal_union_v1/independent_box_v1/`. Results go in `score/results.json` with a separate digest. No selection, real annotation or scoring command for this study has been executed.

## Implementation checks

The two retrospective runs produced byte-identical per-image JSON and CSV. The later run uses atomic CSV publication. The 31 focused tests passed, including six synthetic tests of the new implementation. Chrome exercised the blinded reviewer with synthetic photographs, forward and reverse drawing, fit, 2× and 4× native coordinate mapping, undo, confirmation, recovery of saved rectangles, revisions and completion. Requests for crops, masks and unassigned photos were denied. The historical report checksums and all 721 archived payloads matched.

```bash
.venv/bin/python -m pytest -q tests/test_crop_validation.py tests/test_verification_protocols.py \
  tests/test_segmentation.py tests/test_fragments.py tests/test_offline.py
```
