# SEEDRA methodology

[Design evidence](evidence.md) · [Experiment matrix](experiments.md) · [Reproduction](runbook.md)

The team collected RGB photographs of seeds on a common surface. The unit of analysis is a photograph. The data audit and the segmentation and crop studies are complete. The classification protocol below describes planned experiments. Classification accuracy has yet to be measured.

## 1. Observation unit and label encoding

The input unit is one catalogued seed photograph. The audited population is 5,190 rows in `data/dataset.csv` and 5,190 matching files under `data/raw/{licensed,unlicensed}/`. The columns are image name, relative path, license type, crop type and quality. The CSV source field `license_type` becomes `license_status`. Model inputs exclude names, paths, EXIF and label metadata. UUIDv5 identifiers come from the original relative keys. The original catalog and audit are retained privately.

| Attribute in canonical order | 0 | 1 | Interpretive limit |
|---|---|---|---|
| Source category | licensed | unlicensed | The supplied category alone cannot establish legal certification, cultivar purity or a causal difference in the seed. |
| Crop label | kumra | usta | Use these recorded names until botanical identities are confirmed. |
| Visible condition | good | bad | The recorded condition may involve spots or breakage. Viability, pathology and germination require separate evidence. |

Define labels $(a,c,q)\in\{0,1\}^3$ and joint ID $y=4a+2c+q$. The schema enumerates the Cartesian product in that order. A photographed object may contain multiple pieces. There is no authenticated one-to-one mapping between files and biological specimens, collection lots or waves.

### Integrity and exclusions

The [auditor](../src/data/manifest.py) reconciled file presence, path labels, decoded content, orientation, dimensions, byte SHA-256 and oriented pixel SHA-256. All 5,190 decoded. It found 70 distinct exact duplicate pairs with contradictory crop labels. Both records in each pair were quarantined, leaving 5,050 eligible images. Counting the same family under both hash fields would double-count it. There were no same-label exact pairs. All eligible images remain in classification regardless of automatic mask success.

For similarity screening the pipeline resizes grayscale to 32 × 32 with Lanczos, takes the top-left 8 × 8 DCT block, thresholds coefficients by the median excluding DC and packs 64 bits. Hamming distance at most four defines an edge. Of 720 reported pairs, 648 have both endpoints eligible. The eligible graph's transitive closure produces 4,670 groups. Exact hashes and any evidence-backed identifiers are also checked for cross-partition conflicts. Similarity groups are the units used for leakage checks and resampling. Their statistical independence and shared biological origin are assumptions, not established properties.

## 2. Frozen classification split

[Aggregate manifest](classification_v2.json) · [Allocator](../src/data/classification.py) · [Figure 1](figures/01-dataset.svg)

The original `development_frozen_v1` split contained 3,031 training, 757 validation and 1,262 reserved images. Historical preprocessing studies keep those identities. The classification split `classification_v2` (algorithm 3, seed 20261215) was created **before substantive neural training**, using only existing metadata. It keeps 758 images exclusively from the previously reserved cohort, with no prior confirmatory classification access in the project ledger. Of 504 released records, 443 entered training and 61 validation. The original train and validation assignments were also redistributed within development. No raw photographs were opened for partition selection. A metadata-only join found two current test records in the lineage of an earlier inventory contact sheet. This establishes historical rendering. Who viewed the sheet and whether it influenced anyone are unknown. The isolation claim covers documented classification access.

The 758 test images belong to 484 pHash components. These are visual similarity groups, without verified specimen, session or lot identities. The largest contains 66 records. Multi-member groups cover 335/758 test images and 28/505 validation images. The Kish ratio $(\sum_g n_g)^2/\sum_g n_g^2=66.9$ describes weight concentration under perfect within-group dependence and independent equal-variance groups. It does not measure the effective sample size of the study or macro-F1.

1. Retain the original group IDs, defined by the minimum sample ID in each connected component. Protect the union of the 200 segmentation and 64 box-study groups. All 264 distinct groups were already outside the original holdout. The new training set includes 240 annotated records and validation includes 24. Human outlines and boxes never serve as classifier inputs.
2. Independently apportion the 758 test and 505 validation quotas across the eight eligible class totals using the largest-remainder rule. Break ties by ascending joint ID. Allocate test from the original holdout first, then validation from the remaining 4,292 records. Training receives the complement.
3. In each candidate pool let $N_j$ be its class count, $R_j$ its count in multi-member groups and $t_j$ the target. Process multi-member groups by decreasing size and then by SHA-256 of canonical JSON `[version, seed, partition, group]`. Add a group only when no class exceeds quota and it strictly reduces $\sum_j N_j(x_j-t_j R_j/N_j)^2$, where $x_j$ is the number already selected from such groups. Fill remaining quotas from singletons ordered by the same partition-specific hash. Failure to fill exactly aborts publication. This deterministic heuristic approximates the multi-member mix and does not ensure equal sampling probability.
4. Validate coverage, component consistency, every eligible edge, class support, protected IDs, old-holdout ancestry and fixed digests. Publish the CSV and JSON as a new private bundle. The versioned reader checks both historical and current pins. The [research authorization](../configs/production/research_v2.json) binds the new split, while `research_v1` stays archived.

| ID and joint class | Eligible | Train images / groups | Validation images / groups | Confirmatory images / groups |
|---|---:|---:|---:|---:|
| 0 licensed kumra good | 736 | 551 / 543 | 74 / 73 | 111 / 94 |
| 1 licensed kumra bad | 640 | 480 / 474 | 64 / 60 | 96 / 70 |
| 2 licensed usta good | 753 | 565 / 539 | 75 / 71 | 113 / 47 |
| 3 licensed usta bad | 514 | 386 / 384 | 51 / 51 | 77 / 74 |
| 4 unlicensed kumra good | 767 | 575 / 559 | 77 / 74 | 115 / 39 |
| 5 unlicensed kumra bad | 699 | 524 / 516 | 70 / 69 | 105 / 89 |
| 6 unlicensed usta good | 752 | 564 / 550 | 75 / 73 | 113 / 83 |
| 7 unlicensed usta bad | 189 | 142 / 135 | 19 / 18 | 28 / 12 |
| **Distinct totals** | **5,050** | **3,787 / 3,698** | **505 / 488** | **758 / 484** |

No group crosses partitions. Fourteen groups span multiple labels, so class-specific group counts need not sum to the overall total. The largest groups contain 3, 6 and 66 images in training, validation and confirmation respectively. The original reserve concentrated multi-member components. Consequently the new confirmatory set still has more clustering, despite close class stratification. Treat image-level scores and group-level uncertainty separately. Unknown lot, camera and time effects could cross partitions. Earlier exploratory analysis saw development images, so validation is selection evidence.

## 3. Segmentation and cropping

The [development studies](evidence.md#foreground-and-crop-selection) explain the choice of a fragment-aware foreground mask and a separate crop rule. The mask controls which pixels remain visible in the segmented view. The crop rule controls the framing of both cropped views. Both independent studies missed a prespecified geometric requirement.

### Frozen automatic inference

[Figure 2](figures/02-preprocessing.svg) · [Classical and SAM routines](../src/segmentation/methods.py) · [Routing](../src/segmentation/routing.py)

1. Decode by content, correct EXIF orientation, use the first audited frame, composite transparency on white, and convert to RGB. The native renderer uses embedded ICC conversion through LittleCMS, supported SDR NCLX transfer and primary conversion for HEIF, or an explicit sRGB assumption for untagged data. Unsupported encodings raise an error. The 121 DNG-named files in this collection have JPEG signatures. The post-decode 8-bit oriented sRGB raster defines pixel fidelity. The historical predictor retains its own oriented decoder, ICC handling and aspect-preserving Lanczos comparison grid of maximum side 1,024. Color management does not establish physical color calibration.
2. The primary classical proposal $P$ uses robust Lab contrast against eight inset strips. Sample every fourth pixel on four rows and four columns at 8%, 16%, 84% and 92% of height and width respectively, truncating to integer indices. Center each channel on the pooled median and divide by 1.4826 times its median absolute deviation, with respective floors 6, 3 and 3. Gaussian smoothing, Otsu thresholding with a floor, a 7 × 7 elliptical close, component selection and hole filling yield the candidate. Sobel is the backup, using a thumbnail of maximum side 512, per-channel gradients, Otsu, two 15 × 15 closings, border-connected exterior removal and quality checks. Component selection excludes near-frame candidates, area fractions outside 0.002–0.72, aspect below 0.18 and fill below 0.22. Ranking favors substantial, compact, central regions.
3. `fragment_individual` uses a frozen SAM 2.1 Hiera Small model followed on rejection by Hiera Large, then the validated proposal. Each prompt includes a margin of the greater of four grid pixels and rounded 12% of the longer extent. SAM quality must be at least 0.55. The selected component must retain at least 80% of its proposed SAM mask and reach proposal IoU 0.25. Rank by predicted quality plus half the IoU. The 12% prompt margin is distinct from 10% production padding.
4. A second fragment must be uniquely plausible in the unclosed contrast image. Require area ratio 0.20–3, centroid distance at most 1.1 times the sum of square-root areas, gap at least two pixels and at most 0.45 times the square root of the smaller area, and median Lab distance at most 20. On paired cases require IoU at least 0.5 and proposal coverage at least 0.65, preserving eight-neighbor separation. Individually refine or revert to the validated anchors. Union only the accepted pieces to obtain foreground $M$. Preserve gaps.
5. `proposal_union_v1` projects $P\cup M$ by nearest neighbor to native coordinates. Enclose it in a tight half-open rectangle, add $\lceil0.10\max(w,h)\rceil$ per edge and clip to the image. Missing localization or segmentation retains the full frame. Reuse is restricted to 200 pinned automatic development predictions, regenerating their classical anchors. All other cases use the same frozen CUDA pipeline. No reference enters inference.

## 4. Offline images, supports and photometry

The offline cache uses three lossless PNG views under `data/preprocessed/`, all in `native_union_v1`. Uncropped contains the entire native image. Cropped contains all native pixels in the rectangle. Segmented uses the identical rectangle and substitutes RGB (128,128,128) outside $M$. Better cropping can preserve tissue in cropped while that tissue remains suppressed in segmented. No enhancement, denoising, permanent resize or lossy re-encoding is applied. Full-frame binary support and background planes, and categorical region labels, are stored separately. A failed mask yields an unchanged full photograph for cropped, a uniform neutral frame for segmented, empty supports and invalid photometry. Failures stay in every denominator.

[Figure 5](figures/05-regions.svg). On each connected piece $k$ compute Euclidean distance to exterior, with a zero border. Boundary pixels satisfy $0<d_i\leq0.25\max_{j\in k}d_j$. The remaining foreground is interior. Holes and spaces remain exterior. Cached shape diagnostics comprise frame occupancy, box aspect, net contour fill, compactness $4\pi A/P^2$ using summed contours and perimeters including holes, gray SD and Laplacian variance. These six diagnostics are outside the A6 classifier.

Conservative background uses whole 16 × 16 comparison-grid tiles away from the outer frame and the mask box expanded by $\max(16,\operatorname{round}(0.20\max(w,h)))$. Each tile must have all robust appearance distances below 2.8 and mean grayscale gradient magnitude below 65. Project its support by nearest neighbor. Only real source pixels contribute.

For native sRGB pixels define $u_i=(L_i^*/100,a_i^*/128,b_i^*/128,S_i)$ from OpenCV float RGB to Lab and HSV saturation. Pool across all foreground pieces. Absolute photometry is the concatenation of population mean and population SD (eight values). Relative photometry subtracts the background mean from the foreground mean (four values). Absolute validity requires nonempty foreground. Relative validity additionally requires at least 1% of the full native image in the safe background and explicit opt-in. There is no raw background token. Segmented arms prohibit background descriptors. Statistics are computed before spatial augmentation, excluding padding and artificial fill.

The writer verifies raw SHA-256, atomically publishes six PNGs and then each record, and publishes the complete index last. Records bind method route, geometry, fallback, profile, descriptors, split and protocol. Verification reconciles source pixels, geometry, projected supports, recomputed descriptors and all hashes before issuing `verified.json`. This engineering check does not certify biological coverage. See the [authorization checker](../src/data/production.py).

## 5. Input transformation

[Implementation](../src/data/transforms.py). Choose the native view and cut its corresponding support by exactly the same rectangle. Training samples independent horizontal and vertical flips with probability 0.5 each and an angle $\theta\sim U[-15^\circ,15^\circ]$. Let $(w,h)$ be view dimensions, $s$ the target side (512 in the active study; 384 remains supported for optional runs), $c=|\cos\theta|$, $b=|\sin\theta|$. Scale isotropically by

$$
r=\frac{s-4\,\mathbf 1_{\theta\ne0}}{\max(wc+hb,wb+hc)}.
$$

This conservative fit shrinks the image to accommodate the expanded rotated rectangle and four-pixel allowance. The change in apparent scale depends on aspect ratio and angle. Shared augmentation does not establish equal biological invariance across categories. Round each resized dimension, lower bounded by one. Resize RGB directly from native resolution with antialiased bicubic sampling. Apply flips, bicubic rotation with canvas expansion and centered padding with RGB 128. A clipping check guards the canvas. Boundary, interior and all-source content indicators follow the same geometry with box resizing, bilinear rotation and zero padding. Clamp bands so their sum never exceeds content. Compute foreground as this sum. At feature resolution apply area interpolation to obtain fractional occupancy. The cached color vector characterizes the original foreground irrespective of orientation and scale. It is never estimated from the interpolated tensor.

Evaluation omits random transforms. Translation and extra shrink are disabled. No grayscale conversion, photometric jitter, erasing, MixUp or CutMix is used. Divide RGB by 255, subtract $(0.485,0.456,0.406)$ and divide by $(0.229,0.224,0.225)$ for the primary backbone. Other encoders follow the [registry](../src/models/registry.py), including 0.5 mean and SD for MaxViT Base and EfficientNetV2-S and identity scaling after division by 255 for MobileViT-S.

## 6. SEEDRA mathematical contract

[Figure 3](figures/03-seedra.svg) · [Frozen settings and source hashes](../configs/production/seedra_v2.json) · [Readout](../src/models/seedra.py) · [Task semantics](../src/models/classifier.py)

### Backbone and projection

For $X\in\mathbb R^{B\times3\times s\times s}$ use the pretrained timm `convnext_base.dinov3_lvd1689m` once. Retain four hierarchical maps $F_j$ and compute the encoder's own normalized pooled pre-logit representation $g_0\in\mathbb R^{1024}$ from its final map. All subsequent formulas omit the batch index. The following pre-projection dimensions were observed in bounded CUDA checks.

| Stage | Stride | At 384, C × H × W | At 512, C × H × W | Evidence |
|---|---:|---|---|---|
| 1 | 4 | 128 × 96 × 96 | 128 × 128 × 128 | Local deviation |
| 2 | 8 | 256 × 48 × 48 | 256 × 64 × 64 | Deviation and regional moments |
| 3 | 16 | 512 × 24 × 24 | 512 × 32 × 32 | Regional moments |
| 4 | 32 | 1,024 × 12 × 12 | 1,024 × 16 × 16 | Deep context |

Use independent biased $1\times1$ projections and positionwise channel LayerNorm, $x_{ji}=\operatorname{LN}_j(W_j F_{ji}+b_j)\in\mathbb R^{192}$. The bypass is $g=\operatorname{LN}_g(W_g g_0+b_g)$ with width $d=192$. LayerNorm uses learned affine parameters and the PyTorch default $\epsilon=10^{-5}$. The bypass retains a route from the pretrained representation even if support is poor. Its input is native pooled context and the tensor reaching the classifiers is projected.

### Signed local deviation D

[Figure 4](figures/04-residual.svg). A small spot could be diluted by global averaging. The following mechanism tests sensitivity to both signs of a foreground-relative deviation. At stages 1 and 2 let $w_i$ denote fractional foreground mass. For each site use the in-bounds sites of its centered $5\times5$ window excluding the center, $\mathcal N_i$, with zero mass outside the map. Compute in FP32

$$
m_i=\sum_{k\in\mathcal N_i}w_k,\qquad
r_i=x_i-\frac{\sum_{k\in\mathcal N_i} w_k x_k}{\max(1,m_i)},\qquad
v_i=w_i\mathbf 1[m_i\ge1].
$$

Implementation uses stride-one sum pooling with two-pixel padding and subtracts the center. For $\sigma\in\{+1,-1\}$ and each channel $l$,

$$
D_{j,l}^{\sigma}=\frac{1}{4}\left[\operatorname{LSE}_{i:v_i>0}(4\sigma r_{i,l}+\log v_i)-\log\sum_i v_i\right].
$$

This is normalized weighted LogSumExp with coefficient four. Both signs operate on the full residual. Small mass is downweighted, spatial count is normalized and large deviations receive greater influence. These are learned feature deviations with no assigned biological interpretation. Zero total valid mass invalidates both signs and yields finite zero output.

### Regional evidence M and context C

At a stage define $A=\sum_i a_i$ for the chosen occupancy field. When $A>0$ the channelwise population statistics are

$$
\mu=\frac{\sum_i a_i x_i}{A},\quad
s_x=\sqrt{\max\left(0,\frac{\sum_i a_i(x_i-\mu)^2}{A}\right)+10^{-6}},\quad
H(x,a)=[\mu\Vert s_x]\in\mathbb R^{384}.
$$

Zero mass invalidates the token. At stages 2 and 3 use $M_{j,R}=W_j^M H(x_j,a_{j,R})+b_j^M$ for boundary and interior $R$. Each stage shares its 384-to-192 projection between the two bands. Contrasting bands may distinguish damage near the edge from variation within the specimen. The context pair is $g$ and $W^C H(x_4,w_4)+b^C$ with an independent 384-to-192 projection. If the mask fails, D and M are invalid, and the deep token uses nonpadding content. The native token is always valid. A uniform failed segmented view cannot provide the original tissue information through either route.

### Photometric evidence P and ordered tokens

Independently map the eight absolute and four relative statistics in Section 4 to width 192 with a biased linear map followed by LayerNorm. The hypotheses are that native color statistics may survive fine-scale detail loss and that a relative difference may reduce shared lighting effects. A relative vector may also carry nuisance capture information. Invalid color inputs are zeroed before projection and invalid outputs are masked. Only the designated cropped comparison opts in to relative evidence.

| A6 slots, in order | Source |
|---|---|
| 1, 2, 3, 4 | $D_1^+,D_1^-,D_2^+,D_2^-$ |
| 5, 6, 7, 8 | Stage 2 boundary, stage 2 interior, stage 3 boundary, stage 3 interior |
| 9, 10 | Projected native context, stage 4 moments |
| 11, 12 | Absolute, background-relative chromaticity |

For evidence $e_k$ and learned identities $p_k$, set $T_k=e_k+p_k$ for valid slots and zero otherwise. The sequence has shape $B\times12\times192$. Disabled relative evidence leaves at most eleven valid slots in the default segmented arm. Its projection receives no useful gradient there. Empty slots receive neither attention mass nor identity signal.

### Attribute queries, classifiers and objective

[Figure 6](figures/06-attention.svg). Let $Q\in\mathbb R^{3\times192}$ hold learned queries in canonical label order. Both $Q$ and token identities start as independent normal draws with SD 0.02. A single four-head cross-attention layer performs a different read for each task. For head $h$ with biased linear projections of output width 48, let $B_k=0$ on valid keys and $-\infty$ otherwise. In FP32 compute

$$
U_h=\operatorname{softmax}_{k}\left(\frac{Q_h(Q)K_h(T)^\top}{\sqrt{48}}+\mathbf 1 B^\top\right)V_h(T),\quad
Z=\operatorname{LN}\left(Q+W^O[U_1\Vert U_2\Vert U_3\Vert U_4]+b^O\right).
$$

Here the output affine acts on the last dimension. The attention module has zero attention dropout. Each task $t$ uses its own MLP

$$
\ell_t=W_{t,2}\operatorname{Dropout}_{0.1}\!\left(\operatorname{GELU}(W_{t,1}[g\Vert Z_t]+b_{t,1})\right)+b_{t,2},
\qquad 384\rightarrow192\rightarrow2.
$$

Dropout is active only during training. With $p_t=\operatorname{softmax}(\ell_t)$ the unweighted default batch objective is

$$
\mathcal L=-\frac1{3B}\sum_{i=1}^B\sum_{t=1}^3\log p_{it}(y_{it}),\qquad
P_i(4a+2c+q)=p_{i1}(a)p_{i2}(c)p_{i3}(q).
$$

The eight products sum to one. The highest joint probability determines the predicted class and its bits. Ties use the first index. Exact accuracy is the fraction with all three bits correct. This factorization imposes conditional independence given the image despite a shared representation. Attribute interactions in the joint uncertainty can be missed. There is no eight-logit head in A6.

## 7. Controlled comparisons

[Figure 7](figures/07-evaluation.svg) · [Run matrix and interpretation](experiments.md)

Readout comparisons hold the encoder, pretrained weights, view, resolution, split, seed, augmentation, objective and optimization settings fixed. For comparisons across encoders, each uses its own pretrained weights and prescribed normalization. Differences can reflect architecture, pretraining or both. Report model size, input size, effective batch, hardware, wall time, peak GPU memory, fallback counts and selected epoch with the performance measures. Retain every eligible sample in the denominator.

## 8. Optimization and checkpoint selection

Use [native settings](../configs/study.yaml) and the [training loop](../src/training/engine.py). Every training image is sampled once per shuffled epoch. Validation uses all 505 records with deterministic transforms. There is no dedicated calibration fold. Use full fine-tuning, no class weighting, resampling or label smoothing by default. Run deterministic CUDA algorithms with BF16 autocast, FP32 loss and reductions, microbatch four and accumulation of eight microbatches. Accumulate sample-summed gradients, divide by actual sample count before clipping global norm to 1, then update. A full epoch has 947 microbatches and 119 optimizer updates with a final partial update of 11 images. Peak effective batch is 32.

Use AdamW with default $\beta=(0.9,0.999)$ and $\epsilon=10^{-8}$, encoder LR $5\times10^{-5}$ and all other LR $5\times10^{-4}$. Weight decay is 0.03 except biases, rank-zero and rank-one parameters and GRN parameters, which have zero decay. This common rule spans all arms and can differ from an encoder library’s own exemptions. For 20 epochs $N=2380$ planned updates and $W=\operatorname{round}(0.075N)=178$ by ties-to-even rounding. The zero-based update multiplier is

$$
\lambda(t)=\begin{cases}
(t+1)/W & t<W,\\
[1+\cos(\pi(t-W)/\max(1,N-W))]/2 & t\ge W.
\end{cases}
$$

Select the highest validation macro-F1 over all eight joint classes. Break ties by higher exact accuracy and then earlier epoch. Stop after six consecutive epochs without improvement or at epoch 20. Record all validation decisions. Freeze comparisons, selected models, preprocessing, hyperparameters and exact best-checkpoint hashes before final inference. The validation set is reused across many comparisons and resulting selection estimates can be optimistic.

### Optional tuning

[Search protocol](../configs/experiments.yaml). If chosen, give each selected base the same caps of eight trials, five epochs per trial and four GPU wall-clock hours, counting failed and pruned trials. Use identical data and validation selection criteria. TPE starts with three random trials. Median pruning uses three startup trials and two warmup steps. Base seed 42 plus the trial number controls trial initialization and suggestions. Optimize best validation joint macro-F1. Sample encoder LR from $[5\cdot10^{-6},10^{-4}]$, head LR from $[5\cdot10^{-5},10^{-3}]$ and decay from $[0.001,0.1]$ on log scales. Dropout (baseline dropout for A0) and smoothing are uniform in $[0,0.3]$ and $[0,0.1]$. Report the actual spend, pruned runs and any selected departures from defaults. Separate study names are required for different bases on the same encoder. A short-trial winner is a proposal for a budgeted full fit. Search noise, seed variation and short horizons may change ordering.

## 9. Evaluation, uncertainty and reproducibility

[Metrics](../src/evaluation/metrics.py) · [Reports](../src/evaluation/report.py) · [Optional scaling](../src/evaluation/temperature.py). Primary reporting uses raw softmax probabilities throughout. Report exact joint accuracy, fixed-vocabulary macro-F1, confusion matrix with true labels on rows, per-class support, precision, recall and F1, weighted scores, balanced accuracy, worst observed recall and MCC. Undefined precision and recall contribute zero in the all-class macro calculation. Also show present-class summaries. Binary AUROC and average precision require both labels and are otherwise undefined. Joint versions use one-versus-rest with defined-class averaging. Attribute decisions come from the joint argmax. For each attribute, sum both disjoint joint-bit partitions in float64 and normalize the two masses together. Validate shape, finite nonnegative values and unit mass within absolute tolerance 0.00001 before normalization. Retain both masses even if the positive scalar rounds to one. Preserve joint argmax ordering and first-index ties. Score direct heads independently and show distinct head plots only for joint auxiliary heads.

For each joint or binary distribution let $c_i=\max_k p_{ik}$ and $z_i$ indicate top-class correctness. Partition confidence into ten equal-width bins $I_b$ with left endpoints included and 1 assigned to the last bin. Plot observed accuracy against mean confidence for each nonempty bin. Compute

$$
\mathrm{ECE}=\sum_b\frac{|I_b|}{n}|\bar z_b-\bar c_b|,\qquad
\mathrm{Brier}=\frac1n\sum_i\sum_k(p_{ik}-\mathbf1[y_i=k])^2,\qquad
\mathrm{NLL}=-\frac1n\sum_i\log p_{i,y_i}.
$$

Use natural logs floored at probability $10^{-15}$ for reported metrics. Report mean entropy $-\sum_k p_{ik}\log p_{ik}$ in nats averaged across images. Sort by descending confidence and include all tied observations at once. For coverage $C_j$ the risk $R_j$ is error fraction among retained records. With $C_0=0$, AURC is $\sum_j(C_j-C_{j-1})R_j$. ECE is bin-dependent and selective risk is descriptive. No field rejection policy is inferred.

Optional supplementary temperature scaling happens only **after selection**. For each enabled logit head minimize validation mean CE of logits divided by $T$ by bounded scalar optimization over $\log T\in[-4,4]$. Recompute joint probabilities and marginals. Use all 505 validation predictions again and explicitly label their calibrated assessment `in_sample_reused_validation`. These predictions informed checkpoint and model selection and the same labels fit the temperatures. This assessment provides no independent calibration estimate. Lock the fit receipt before final access. Never fit on confirmatory predictions. If planned, apply fixed temperatures to the same cached final logits and report raw and scaled results side by side.

Before first access register all selected runs, seeds, roles, hashes, split, holdout and analysis policies together with any exact verified fit. The primary estimates are image-weighted joint accuracy and fixed-class macro-F1. Also report a descriptive sensitivity excluding the five largest similarity groups by descending size with ascending group ID for ties. Never substitute that subset for the full result. For 95% uncertainty intervals sample the observed number of groups with replacement 1,000 times, keeping all members of each sampled group and using the run seed. Recompute accuracy and fixed-class macro-F1, then take the 2.5th and 97.5th percentiles. Paired development comparisons use the same group draws for aligned sample IDs and seeds and report right minus left. The comparison command excludes confirmatory outputs. Report mean and sample SD across seeds separately, leaving SD undefined for a single seed. Do not pool repeated predictions as independent samples. Clustering, sparse classes, rare events and a small number of seeds limit inference. The intervals condition on the fitted checkpoints. Exploratory comparisons carry selection and multiplicity risk.

Keep the exact source snapshot, dependency lock, configuration, device details, pretrained and cache digests, partition manifest, seeds, histories, validation predictions, checkpoint hashes, calibration receipts if used and final authorization ledger. Python, NumPy and Torch are seeded, loaders use seed plus epoch and spawned workers initialize from Torch seeds. Epoch commits preserve optimizer, schedule and random state for recovery. Determinism across hardware and library releases is unproven. Disclose the two historical failures, potential segmentation assistance bias, image acquisition confounding, possible unmeasured duplication, unequal class support and uncertain link between photographed appearance and agricultural outcomes. No results here establish external validity.

## Figures

[Figure 1](figures/01-dataset.svg) · Dataset assembly and allocation. Of 5,190 photographs, 140 belonged to conflicting exact-duplicate pairs. The remaining 5,050 photographs form 4,670 similarity groups. The 75:10:15 allocation retains the confirmatory subset exclusively from the original reserve while keeping all previously annotated groups in development.

[Figure 2](figures/02-preprocessing.svg) · Native-resolution preprocessing. The validated classical proposal and frozen foreground prediction jointly define the padded crop. Only the final foreground determines pixel retention on the neutral background, region supports and photometric evidence. The two crop-based views use identical native coordinates.

[Figure 3](figures/03-seedra.svg) · SEEDRA with the DINOv3 ConvNeXt-Base encoder. Four hierarchical feature maps contribute to a sequence of twelve evidence slots. The encoder’s native pooled output separately passes through a linear projection and LayerNorm. The resulting g supplies a context token and bypasses attention into each of the three heads. The product of three binary distributions yields the eight joint probabilities.

[Figure 4](figures/04-residual.svg) · Signed foreground-aware local residual evidence. Each site is compared with its supported neighbors in a center-excluded 5 × 5 window. Occupancy-weighted normalized LogSumExp pools both signs independently at each of the first two stages, producing four 192-dimensional vectors.

[Figure 5](figures/05-regions.svg) · Regional and chromatic evidence. Component-specific interior distances separate the outer band from the interior. Stage-specific projections encode weighted moments in each band. Native foreground color statistics supply absolute evidence, with a relative difference available only for enabled cases with sufficient conservative background.

[Figure 6](figures/06-attention.svg) · Task-conditioned readout. Three learned queries attend to valid evidence through four heads of width 48. A residual connection and LayerNorm precede concatenation with the 192-dimensional global bypass. Separate binary classifiers predict the source category, crop and condition.

[Figure 7](figures/07-evaluation.svg) · Development and confirmatory evaluation. All training records contribute to fitting and the full validation set supports checkpoint and model selection. Optional temperature fitting reuses validation predictions after selection. Final inference requires frozen checkpoint identities and separate authorization. Raw probabilities remain the primary analysis.

The [generator](figures/draw.py) writes editable SVGs here. See the [runbook](runbook.md#figure-exports) for publication exports.

---

## 10. Active 224×224 RGB-only SEEDRA Campaign 2 (`seedra_224_burst_70_15_15_v2`)

Sections 1–9 above record the frozen parent `classification_v2` / 512×512 DINOv3 study specification. The active 224×224 eight-model campaign uses the burst-grouped 70/15/15 split (`classification_v4_burst_70_15_15`, fingerprint `119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`, `3,535 / 757 / 758` across 76 indivisible burst super-groups) with [revised_seedra.py](../src/models/revised_seedra.py) and [campaign.py](../src/training/campaign.py). Campaign 1 (`seedra_224_burst_70_15_15_v1`, 30 epochs, patience 8, backbone LR $5\times10^{-5}$) is archived under `results/archive/2026-12-30_campaign1_224_burst_70_15_15/` and `models/archive/2026-12-30_campaign1_224_burst_70_15_15/`.

### Revised SEEDRA architecture (`gated_residual_adaptive_photometry_v2`, 28,923,603 params)

Using ConvNeXt-Tiny (`convnext_tiny.in12k_ft_in1k`, stage feature shapes $96\times56\times56$, $192\times28\times28$, $384\times14\times14$, $768\times7\times7$ at $224\times224$ and native pooled vector $g_0\in\mathbb R^{768}$, $d=192$):

1. **Internal foreground support & spatial cross-attention.** The lightweight FPN `ForegroundMaskHead` predicts soft support $S_0\in[0,1]^{56\times56}$ inside valid letterbox content (supervised with $0.1\times\frac{1}{2}(\mathrm{BCE}+\mathrm{Dice})$ during training only). A $3\times3$ min-pool defines soft interior and boundary bands. Ten non-photometric evidence tokens ($D_1^+,D_1^-,D_2^+,D_2^-,M_{2,\text{bnd}},M_{2,\text{int}},M_{3,\text{bnd}},M_{3,\text{int}},g,C_{\text{deep}}$) attend to three learned attribute queries $Q\in\mathbb R^{3\times192}$ via 4-head cross-attention and residual LayerNorm:
   $$
   Z^{\text{spatial}}=\operatorname{LN}\!\left(Q+\operatorname{MHA}(Q, T_{1:10}, T_{1:10})\right)\in\mathbb R^{3\times192}.
   $$
2. **Post-LayerNorm adaptive photometric reliability gating (Improvement B).** Foreground RGB pixels weighted by upsampled $S_0$ yield eight FP32 Lab/HSV moments $u\in\mathbb R^8$ and validity flag $v_P\in\{0,1\}$. Invalid inputs are zeroed before and after $c_P=\operatorname{LN}_P(W_P u+b_P)\in\mathbb R^{192}$. A lightweight two-layer MLP (`384 -> 64 -> 3`, GELU, 24,835 params) computes per-sample, attribute-specific photometric reliability strictly from RGB-derived features:
   $$
   r=\mathbf 1[v_P]\cdot\sigma\!\left(W_{p,2}\operatorname{GELU}\!\left(W_{p,1}[g\Vert c_P]+b_{p,1}\right)+b_{p,2}\right)\in[0,1]^3,
   \qquad
   Z_a = Z_a^{\text{spatial}} + r_a\,c_P.
   $$
   Applying $r_a$ after `out_norm` prevents subsequent LayerNorm from undoing gate suppression, and excluding photometric tokens from `MHA` guarantees invalid photometric evidence contributes identically zero with no token-ID or attention-bias leakage.
3. **Attribute-specific gated residual classification (Improvement A).** Each attribute $a\in\{\text{license\_status},\text{crop\_type},\text{quality}\}$ combines a direct native-backbone linear classifier (comparable to the matched ConvNeXt-Tiny baseline) with a learnably gated specialized evidence correction (initialized at $\gamma_a^{\text{logit}}=\ln(0.15/0.85)\approx-1.7346$, $\sigma(\gamma_a^{\text{logit}})=0.15$, with no detaching of $g_0$):
   $$
   \ell_a^{\text{base}}=W_a^{\text{base}} g_0 + b_a^{\text{base}},
   \qquad
   \ell_a^{\text{corr}}=\operatorname{MLP}_a([g\Vert Z_a]),
   \qquad
   \ell_a = \ell_a^{\text{base}} + \sigma(\gamma_a^{\text{logit}})\,\ell_a^{\text{corr}}.
   $$
   All three binary attribute heads retain the product-based 8-class joint probability formulation and RGB-only inference contract.

### Shared Campaign 2 optimization schedule (uniform across all 8 models)

- **Budget & optimization:** $224\times224$, BF16, AdamW (weight decay $0.03$, zero decay on $\le 1\text{D}$/bias/GRN including scalar gates), backbone LR $2.5\times10^{-5}$, head/readout LR $5\times10^{-4}$, microbatch $4\times8$ accumulation (effective batch $32$), max $50$ epochs, early-stopping patience $12$, seed $42$.
- **Decoupled cosine horizons:** Learning-rate cosine spans all $50$ epochs ($7.5\%$ linear warmup, $5,550$ total updates at $111$ steps/epoch). Signed-magnitude Grad-CAM background regularization (`0.05` original fallback, `0.025` cropped, `0.0` segmented; $2\text{ px}$ dilation) decays independently on a $30$-epoch cosine horizon: $\lambda_{\text{CAM}}(e)=\frac{1}{2}(1+\cos(\pi(e-1)/29))$ for $1\le e < 30$ and exact $0$ for all $e\ge 30$ (no cosine rebound).
