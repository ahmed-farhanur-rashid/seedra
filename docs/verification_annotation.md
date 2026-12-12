# Verification annotation handover

13 December 2026 · Approved selection `fragment_individual` · Awaiting human review

## Start the workstation

```bash
cd /home/ahmed-farhanur-rashid/my-projects/hybrid-seed-net
.venv/bin/python tools/annotate.py --root . --verification --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The header must show **Verification protocol**. Use one browser tab. Enter your reviewer name. Keep prediction folders, diagnostics and review metadata closed throughout annotation to preserve blinding.

| Queue | Images per joint class | Completed at handover | Starting point |
|---|---:|---:|---|
| Independent trace | 2 | 0/16 | Original photo with a blank outline |
| Candidate-assisted | 13 | 0/104 | A blinded nonempty proposal |

1. **Complete Independent trace first.** Click vertices or drag freehand. Press **C** to close each contour. Add a separate contour for every disconnected specimen piece. Keep genuine gaps open. Use **Erase foreground** and **C** for holes or excess foreground. Machine masks remain unavailable even when reopening an accepted trace. You can edit your own saved outline.
2. **Switch Verification protocol to Candidate-assisted.** Use **V** to compare with the original and **[** or **]** to cycle proposals. Letter slots are shuffled per photo across all methods. Empty predictions have no selectable slot. Switching proposals starts from the selected mask. Correct shared errors or choose **Manual outline**. **R** rejects the current proposal.
3. **Apply the same boundary rules in both queues.** Preserve broken edges, damaged tissue, dark markings and all specimen fragments. Exclude shadows, frames, unrelated objects and actual background visible through holes. Zoom and Shift-drag to inspect fine boundaries. **Z** undoes the last edit. **Enter** outside input fields accepts a reviewed outline. **N** skips an uncertain case for later resolution. The **Case** selector reopens earlier cases. Saving a correction appends a revision.

Wait for **Draft saved locally** before closing with an unfinished trace. Resume with the same command, browser and port. Check the separate counts from another terminal in the checkout.

```bash
.venv/bin/hsn segment status --root .
```

Stop after 16/16 and 104/104 are finalized. No verification scores exist at handover.

## Prospective assignment and reporting

Within each of the eight classes, rank the 15 verification IDs by SHA-256 of the canonical JSON array `["trace",20261213,cohort_fingerprint,id]` and take the first two. Use the separate domain `"order"` to shuffle the case order. Assignment uses no masks, routes or outcome measurements. The stored protocol binds both lists to the selection digest. The server validates the assignment, plan, implementation and tuning report before serving cases. Tuning IDs are outside this workstation. Verification drafts and accepted revisions carry the protocol digest.

After finalization the [manual scoring step](research_runbook.md#3-select-on-80-cases-verify-once-on-120) checks completion and review provenance. Its JSON output includes separate `verification_protocols.independent` and `verification_protocols.assisted` summaries for every method. Report sample size, mean IoU, Dice, precision, recall, boundary F1, mean and minimum crop containment, catastrophes and their rate, available backgrounds and contaminated images for each group. Keep manually redrawn assisted cases in their assigned group. The groups use different specimens. The small independent sample supports a descriptive bias check, with limited precision and no paired estimate of the effect of assistance.

The decision uses all 120 images and the selected method only. The eight locked requirements are mean IoU ≥ 0.90, mean Dice ≥ 0.94, mean recall ≥ 0.95, mean boundary F1 ≥ 0.80, catastrophic rate ≤ 0.05, zero observed contaminated-background images, usable background on ≥ 90% of cases and crop containment ≥ 0.95 **on every specimen**. Production preprocessing remains pending.

## Integrity record

The existing selector recomputed all 1,280 tuning comparisons from 80 current references and 16 methods. All 88 review versions replayed correctly. All 314 archived annotation files and the frozen split hashes matched. The approved method ranked first and passed all eight tuning gates. The selection includes the complete resolved plan, criteria, cohort, prediction recipe, candidate and evaluation implementation digests and tuning report hash. The algorithm and acceptance thresholds are unchanged.

The verification cache contains 600 existing predictions and 1,320 additional CUDA predictions. All 1,920 foreground PNGs passed size, binary mode, pixel count and hash checks. Paired background hashes and cascade parent provenance passed. Chrome loaded all 120 oriented photographs, checked 1,607 assisted overlays against stored hashes and confirmed direct mask requests failed for every independent case. The 256 independent candidate files decoded in an isolated browser page without rendering overlays. The 57 assisted and 10 independent empty predictions remain in the benchmark. No real review writes were made. Synthetic browser tests exercised manual tracing, blocked candidate requests, recovery, corrections, revisions and assisted saves.

Local records under `outputs/reports/segmentation_v1/` are private and should be retained with the predictions and human review files.

| Record | SHA-256 |
|---|---|
| `scores/tune-f4dadf503eab2180.json` | `f4dadf503eab21805be208676b19adefef3993b25a4a95bea61cee4d3b51f7bd` |
| `selection.json` | `5c4a1630657a9cbf3ccc4a82a13f1a34b165a6b4288c64cd9ea7b653641ed464` |
| `annotation-protocol.json` | `c656efce59ac6b9c6a74d3cda68f166da4065d5106d66a7b3cb1d2d6b67042f7` |
| `verification-readiness.json` | `18afe39daa3006cbc7e72a2a5b981826507d70437315d297672d5f6f26707ff4` |
