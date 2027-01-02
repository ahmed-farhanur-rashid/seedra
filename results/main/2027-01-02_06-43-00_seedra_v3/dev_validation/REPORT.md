# SEEDRA-v3 (Swin-Tiny) — Stage 1 Development Validation Comparison (`n = 757`)

| Model | Seed | Best Ep | Best EMA Acc (/757) | Best F1 | Best NLL | Best Bad→Good | Ep30 EMA Acc (/757) | Ep30 F1 | Ep30 NLL | Gates (lic/crop/qual) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `seedra_swin_v3` | 42 | 5 | 82.30% (623) | 0.7876 | 0.5540 | 22/250 | 80.05% (606) | 0.7576 | 0.6894 | 0.360/0.358/0.365 |
| `swin_tiny_patch4_window7_224` | 42 | 1 | 82.69% (626) | 0.8064 | 0.6388 | 52/250 | 78.86% (597) | 0.7420 | 0.7169 | — |
