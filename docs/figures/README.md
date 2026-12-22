# Methodology figures and captions

[Editable source for all seven figures](draw.py) · [Methodology](../methodology.md)

Run from the project root to regenerate. SVG keeps text editable in DejaVu Sans. PDF uses embedded TrueType fonts. PNG previews are 4,800 pixels wide at 600 dpi. Use the vector versions at full text width. The diagrams depict the protocol and model operations without implying classification findings.

```bash
python docs/figures/draw.py
```

**Figure 1.** Dataset assembly and allocation. Of 5,190 photographs, 140 belonged to conflicting exact-duplicate pairs. The remaining 5,050 photographs form 4,670 similarity groups. The 75:10:15 allocation retains the confirmatory subset exclusively from the original reserve while keeping all previously annotated groups in development.

[SVG](01-dataset.svg) · [PDF](01-dataset.pdf) · [PNG](01-dataset.png)

**Figure 2.** Native-resolution preprocessing. The validated classical proposal and frozen foreground prediction jointly define the padded crop. Only the final foreground determines pixel retention on the neutral background, region supports and photometric evidence. The two crop-based views use identical native coordinates.

[SVG](02-preprocessing.svg) · [PDF](02-preprocessing.pdf) · [PNG](02-preprocessing.png)

**Figure 3.** SEEDRA with the DINOv3 ConvNeXt-Base encoder. Four hierarchical feature maps contribute to a sequence of twelve evidence slots. The encoder’s native pooled output separately passes through a linear projection and LayerNorm. The resulting g supplies a context token and bypasses attention into each of the three heads. The product of three binary distributions yields the eight joint probabilities.

[SVG](03-seedra.svg) · [PDF](03-seedra.pdf) · [PNG](03-seedra.png)

**Figure 4.** Signed foreground-aware local residual evidence. Each site is compared with its supported neighbors in a center-excluded 5 × 5 window. Occupancy-weighted normalized LogSumExp pools both signs independently at each of the first two stages, producing four 192-dimensional vectors.

[SVG](04-residual.svg) · [PDF](04-residual.pdf) · [PNG](04-residual.png)

**Figure 5.** Regional and chromatic evidence. Component-specific interior distances separate the outer band from the interior. Stage-specific projections encode weighted moments in each band. Native foreground color statistics supply absolute evidence, with a relative difference available only for enabled cases with sufficient conservative background.

[SVG](05-regions.svg) · [PDF](05-regions.pdf) · [PNG](05-regions.png)

**Figure 6.** Task-conditioned readout. Three learned queries attend to valid evidence through four heads of width 48. A residual connection and LayerNorm precede concatenation with the 192-dimensional global bypass. Separate binary classifiers predict the source category, crop and condition.

[SVG](06-attention.svg) · [PDF](06-attention.pdf) · [PNG](06-attention.png)

**Figure 7.** Development and confirmatory evaluation. All training records contribute to fitting and the full validation set supports checkpoint and model selection. Optional temperature fitting reuses validation predictions after selection. Final inference requires frozen checkpoint identities and separate authorization. Raw probabilities remain the primary analysis.

[SVG](07-evaluation.svg) · [PDF](07-evaluation.pdf) · [PNG](07-evaluation.png)
