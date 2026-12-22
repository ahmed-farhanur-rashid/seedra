"""Regenerate all vector plates and 600 dpi previews with the project Matplotlib."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "SEEDRA",
        "mathtext.fontset": "dejavusans",
    }
)
BLACK = "#191919"
LIGHT = "#f0f0f0"
MID = "#d9d9d9"


def start(h, title, tag):
    global f, ax, labels
    labels = []
    f = plt.figure(figsize=(8, h / 100), dpi=100)
    ax = f.add_axes([0, 0, 1, 1], xlim=(0, 800), ylim=(h, 0))
    ax.axis("off")
    t(18, 23, title, 19, True, align="left")
    t(782, 23, tag, 11, True, align="right")
    line((18, 44), (782, 44), width=1.2)


def t(x, y, s, size=12, bold=False, ink=BLACK, align="center", limit=None):
    obj = ax.text(
        x,
        y,
        s,
        fontsize=size * 0.72,
        color=ink,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
        linespacing=1.33,
    )
    labels.append((obj, limit))


def rect(x, y, w, h, fill="white", ink=BLACK, stroke=0.85):
    ax.add_patch(Rectangle((x, y), w, h, ec=ink, fc=fill, lw=stroke))


def line(*xy, width=0.85, dashed=False):
    ax.plot(*zip(*xy), lw=width, ls="--" if dashed else "-", color=BLACK, zorder=1)


def arrow(*xy, dashed=False):
    if len(xy) > 2:
        line(*xy[:-1], dashed=dashed)
    ax.add_patch(
        FancyArrowPatch(
            xy[-2],
            xy[-1],
            arrowstyle="-|>",
            mutation_scale=10,
            shrinkA=0,
            shrinkB=0,
            ls="--" if dashed else "-",
            color=BLACK,
            lw=0.9,
        )
    )


def box(x, y, w, h, title, detail="", fill="white", size=12):
    rect(x, y, w, h, fill)
    ink = "white" if fill == BLACK else BLACK
    offset = 8.3 * (1 + detail.count("\n")) + 2 if detail else 0
    t(x + w / 2, y + h / 2 - offset, title, size + 1, True, ink, limit=w - 9)
    if detail:
        t(x + w / 2, y + h / 2 + 11, detail, size, False, ink, limit=w - 8)


def down(x, y, b):
    arrow((x, y), (x, b))


def finish(name):
    f.canvas.draw()
    for obj, limit in labels:
        bb = obj.get_window_extent()
        if (
            (limit and bb.width > limit)
            or not f.bbox.contains(bb.x0, bb.y0)
            or not f.bbox.contains(bb.x1, bb.y1)
        ):
            raise ValueError((name, obj.get_text(), bb.width, limit))
    for ext in ["svg", "pdf", "png"]:
        meta = {"Date": None} if ext == "svg" else {"CreationDate": None} if ext == "pdf" else {}
        target = OUT if ext == "svg" else OUT.parents[1] / "outputs" / "figures"
        target.mkdir(parents=True, exist_ok=True)
        f.savefig(target / f"{name}.{ext}", dpi=600, metadata=meta)
    plt.close(f)


def dataset():
    start(464, "Specimen inventory and group allocation", "DATASET  /  75 : 10 : 15")
    box(18, 65, 213, 70, "Acquisition records", "5,190 files and CSV rows\nThree binary labels")
    arrow((231, 100), (265, 100))
    box(
        265,
        65,
        241,
        70,
        "Integrity audit",
        "Path, label and format checks\nByte and oriented RGB hashes",
        LIGHT,
    )
    arrow((506, 100), (544, 100))
    box(544, 65, 238, 70, "Quarantine", "70 conflicting pairs\n140 records excluded", MID)
    down(385, 135, 161)
    box(
        105,
        161,
        560,
        54,
        "5,050 eligible photographs  ·  eight joint classes",
        "648 eligible near pairs  →  4,670 connected components",
        BLACK,
    )
    line((385, 215), (385, 229))
    for x in (203, 596):
        arrow((385, 229), (x, 229), (x, 244))
    box(18, 244, 370, 55, "Original development  ·  3,788", "Includes all 264 annotated specimens")
    box(
        410,
        244,
        372,
        55,
        "Original confirmatory  ·  1,262",
        "Only this pool can supply the new holdout",
    )
    down(203, 299, 339)
    arrow((476, 299), (476, 319), (328, 319), (328, 339))
    t(402, 310, "Release 504", 11, True)
    box(18, 339, 499, 38, "Development  ·  4,292   /   group-stratified allocation", fill=LIGHT)
    for x in [137, 397]:
        down(x, 377, 400)
    for x, head, body in [
        (18, "Training  ·  3,787", "3,698 groups"),
        (278, "Validation  ·  505", "488 groups"),
        (542, "Confirmatory  ·  758", "484 groups"),
    ]:
        box(x, 400, 240, 52, head, body, BLACK if x == 542 else LIGHT)
    down(662, 299, 400)
    t(673, 350, "Retain 758", 11, True, align="left")
    finish("01-dataset")


def preprocessing():
    start(550, "Native-resolution representation construction", "OFFLINE  /  FROZEN")
    box(18, 62, 218, 62, "Audited photograph", "Check ID and byte digest")
    arrow((236, 93), (261, 93))
    box(261, 62, 265, 62, "Decode and orient", "EXIF correction  ·  sRGB")
    arrow((526, 93), (553, 93))
    box(553, 62, 229, 62, "Uncropped PNG", "Full native width × height", BLACK)
    down(326, 124, 155)
    box(
        18,
        155,
        386,
        65,
        "Comparison grid  ·  long edge ≤ 1,024 px",
        "CIELAB anchor, then Sobel if needed",
        LIGHT,
    )
    down(142, 220, 249)
    box(
        18,
        249,
        386,
        79,
        "Individual fragment refinement",
        "Small first, Large on rejection\nValidated classical fallback",
        LIGHT,
    )
    arrow((404, 187), (458, 187))
    box(458, 155, 324, 65, "Validated primary proposal P", "Anchor for prompting and crop geometry")
    down(620, 220, 249)
    arrow((404, 288), (458, 288))
    box(
        458,
        249,
        324,
        79,
        "Geometry from P ∪ M",
        "Project to native grid, enclose all pixels\nPad each side by 10% of longer extent",
        MID,
    )
    t(431, 277, "M", 12, True)
    down(210, 328, 359)
    box(
        18,
        359,
        386,
        71,
        "Final foreground M only",
        "Native support, boundary and interior\nBackground tiles and chromatic moments",
    )
    down(620, 328, 359)
    box(458, 359, 324, 71, "Cropped PNG", "Native RGB in rectangle R", BLACK)
    arrow((667, 124), (790, 124), (790, 395), (782, 395))
    down(620, 430, 461)
    arrow((210, 430), (210, 491), (458, 491))
    box(458, 461, 324, 60, "Segmented PNG", "Same R  ·  RGB 128 outside M", BLACK)
    t(330, 480, "M restricted to R", 11, True)
    t(
        18,
        537,
        "Missing P or M retains the frame. Missing M gives empty supports and a neutral segmented frame.",
        12,
        align="left",
    )
    finish("02-preprocessing")


def architecture():
    start(556, "SEEDRA  ·  four evidence streams", "A6  /  SINGLE ENCODER")
    box(
        18,
        63,
        553,
        50,
        "DINOv3 ConvNeXt-Base  ·  one forward pass",
        "RGB input  B × 3 × S × S     /     S = 384 or 512",
        BLACK,
    )
    box(598, 63, 184, 50, "Aligned evidence", "Masks + descriptors", LIGHT, 11)
    for i, (name, ch, s1, s2) in enumerate(
        zip(
            ["F1", "F2", "F3", "F4"],
            [128, 256, 512, 1024],
            [96, 48, 24, 12],
            [128, 64, 32, 16],
            strict=True,
        )
    ):
        x = 18 + i * 141
        down(x + 65, 113, 141)
        box(x, 141, 130, 59, f"{name}  ·  {ch} ch", f"{s1}²  /  {s2}²")
        down(x + 65, 200, 224)
    box(
        18,
        224,
        553,
        43,
        "Per stage  ·  1 × 1 projection → channel LayerNorm → 192 channels",
        fill=LIGHT,
        size=11,
    )
    down(690, 113, 130)
    t(690, 143, "Masks for D, M, C", 11, True)
    arrow((571, 88), (584, 88), (584, 187), (598, 187))
    box(598, 162, 184, 50, "Native pooled output", "Linear → LayerNorm → g", MID, 11.3)
    arrow((610, 212), (610, 218), (584, 218), (584, 281), (549, 281), (549, 297))
    # Carry g outside the token stack to all heads. Leave a gap at the color path crossing.
    line((782, 187), (787, 187))
    arrow((795, 187), (798, 187), (798, 449), (504, 449), (504, 463))
    arrow((782, 90), (791, 90), (791, 245), (782, 245))
    box(598, 224, 184, 43, "Native color statistics", fill=LIGHT, size=11)
    for i, (head, body) in enumerate(
        [
            ("D   Local residuals", "F1, F2  ·  ± tails\n4 tokens"),
            ("M   Regional moments", "F2, F3  ·  two bands\n4 tokens"),
            ("C   Global context", "g and projected F4\n2 tokens"),
            ("P   Chromatic cues", "Absolute + relative\n2 token slots"),
        ]
    ):
        x = 18 + 194 * i
        down(x + (48 if i == 2 else 91), 267, 297)
        box(x, 297, 182, 72, head, body, LIGHT, 11.8)
        down(x + 91, 369, 396)
    box(
        18,
        396,
        764,
        38,
        "12 × 192 per image   +   learned token identities   /   mask invalid keys and values",
        fill=BLACK,
    )
    down(245, 434, 463)
    box(18, 463, 315, 61, "Three attribute queries", "One cross-attention layer  ·  4 × 48")
    arrow((333, 494), (371, 494))
    box(371, 463, 245, 61, "Three binary MLP heads", "Each receives [g, task readout]", LIGHT)
    arrow((616, 494), (650, 494))
    box(650, 463, 132, 61, "3 × 2 logits", "per image", BLACK)
    t(
        400,
        542,
        "Projected native pool g bypasses attention. The relative slot is masked in background-free arms.",
        11.7,
    )
    finish("03-seedra")
    svg = OUT / "03-seedra.svg"
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))


def residual():
    start(373, "Signed foreground-local residual evidence", "D  /  STAGES 1 AND 2")
    t(113, 74, "5 × 5 neighborhood", 13, True)
    for y in range(5):
        for x in range(5):
            value = (
                BLACK if (x, y) == (2, 2) else "white" if x + y < 2 or x == 0 and y == 2 else MID
            )
            rect(33 + x * 32, 94 + y * 32, 32, 32, value)
    t(113, 174, "i", 16, True, "white")
    rect(25, 277, 11, 11, MID)
    t(43, 282, "Foreground neighbors", 11, align="left")
    rect(25, 297, 11, 11)
    t(43, 302, "Zero occupancy", 11, align="left")
    rect(25, 317, 11, 11, BLACK)
    t(43, 322, "Excluded center", 11, align="left")
    arrow((193, 174), (225, 174))
    box(
        225,
        64,
        557,
        54,
        "Projected feature G and foreground occupancy W",
        "Per image, channel and location  ·  area-resized support",
        LIGHT,
    )
    down(503, 118, 138)
    box(
        225,
        138,
        557,
        72,
        "Neighbor reference, center removed",
        "mᵢ = Σⱼ Wⱼ      ·      μᵢ = Σⱼ WⱼGⱼ / max(1, mᵢ)      ·      Rᵢ = Gᵢ − μᵢ\nPool with wᵢ = Wᵢ when mᵢ ≥ 1, otherwise wᵢ = 0",
    )
    for x, title, expr in [(359, "Positive tail", "+4Rᵢ"), (648, "Negative tail", "−4Rᵢ")]:
        down(x, 210, 235)
        box(x - 134, 235, 268, 60, title, f"[ LSE({expr} + log wᵢ) − log Σ wᵢ ] / 4", LIGHT, 11.5)
        down(x, 295, 319)
    box(
        225,
        319,
        557,
        40,
        "D1+, D1−, D2+, D2−   ·   four 192-vectors   ·   empty support masked",
        fill=BLACK,
        size=11.7,
    )
    finish("04-residual")


def regions():
    start(435, "Regional and chromatic evidence", "M + P  /  TWO SUPPORT SYSTEMS")
    for x in [18, 411]:
        box(
            x,
            62,
            371,
            40,
            "Regional moments  ·  stages 2 and 3"
            if x == 18
            else "Color statistics  ·  full native sRGB",
            fill=BLACK,
        )
    ax.add_patch(Ellipse((129, 171), 145, 90, angle=-19, ec=BLACK, fc="#999999"))
    ax.add_patch(Ellipse((129, 171), 120, 67, angle=-19, ec=BLACK, fc="white"))
    ax.add_patch(Ellipse((234, 151), 51, 42, angle=15, ec=BLACK, fc="#999999"))
    ax.add_patch(Ellipse((234, 151), 40, 31, angle=15, ec=BLACK, fc="white"))
    line((153, 203), (244, 203))
    t(251, 203, "Boundary", 12, align="left")
    line((134, 169), (186, 117), (273, 117))
    t(278, 117, "Interior", 12, align="left")
    t(203, 240, "Per connected piece  ·  boundary if d ≤ 0.25 dₘₐₓ", 12)
    box(
        18,
        265,
        371,
        67,
        "Stage-aligned fractional occupancy",
        "Weighted channel mean and SD in each band\n384 → 192, shared by the two bands per stage",
        LIGHT,
    )
    down(204, 332, 359)
    box(
        18,
        359,
        371,
        58,
        "Four 192-vectors",
        "M2 boundary, M2 interior, M3 boundary, M3 interior",
        size=11.2,
    )
    box(
        411,
        124,
        371,
        59,
        "Four channels per pixel",
        "L* / 100, a* / 128, b* / 128, HSV saturation",
        LIGHT,
    )
    for x, h, d in [(499, "Foreground", "Final mask M"), (694, "Background", "Safe 16 × 16 tiles")]:
        down(x, 183, 207)
        box(x - 88, 207, 176, 46, h, d, size=11)
        down(x, 253, 278)
    box(411, 278, 176, 53, "Absolute  ·  8", "Mean and SD", LIGHT)
    box(606, 278, 176, 53, "Relative  ·  4", "Mean fg − mean bg", LIGHT, 11)
    arrow((580, 253), (580, 264), (636, 264), (636, 278))
    for x in [499, 694]:
        down(x, 331, 359)
    box(
        411,
        359,
        371,
        58,
        "Two linear projections + LayerNorm",
        "Relative invalid if disabled or background < 1%",
        size=11.5,
    )
    finish("05-regions")


def attention():
    start(464, "Attribute-conditioned cross-attention", "A6  /  TASK READOUT")
    box(18, 63, 220, 62, "Learned queries Q", "3 × 192", LIGHT)
    box(
        273,
        63,
        306,
        62,
        "Evidence + identity embeddings",
        "12 × 192  ·  invalid slots zeroed",
        LIGHT,
    )
    box(613, 63, 169, 62, "Global bypass g", "192 per image", BLACK)
    down(128, 125, 153)
    down(426, 125, 153)
    box(
        18,
        153,
        561,
        70,
        "Four attention heads  ·  48 dimensions each",
        "A = softmax(Q′Kᵀ / √48 + mask)     ·     H = AV\nMask invalid columns before normalization",
    )
    down(298, 223, 251)
    box(
        18,
        251,
        561,
        45,
        "Z = LayerNorm(Q + output projection of concatenated heads)",
        fill=LIGHT,
        size=12,
    )
    arrow((697, 125), (697, 305), dashed=True)
    down(298, 296, 305)
    # Global features enter the MLP inputs, outside the attention residual.
    for x, task in [(140, "Recorded source"), (400, "Crop type"), (660, "Visible condition")]:
        down(x, 324, 341)
        box(x - 122, 341, 244, 58, task, "384 → 192 → 2 logits", BLACK)
        down(x, 399, 421)
    box(
        18,
        305,
        764,
        19,
        "Per task   [g, z]  →  Linear  →  GELU  →  Dropout 0.1  →  Linear",
        fill=MID,
        size=11,
    )
    box(
        18,
        421,
        764,
        33,
        "Three binary softmax distributions  →  eight joint probabilities by product",
        fill=LIGHT,
    )
    finish("06-attention")


def protocol():
    start(431, "Model selection and final evaluation", "PROTOCOL  /  DEVELOPMENT FIRST")
    box(18, 63, 362, 57, "Training  ·  3,787", "Full fine-tuning on the training partition", LIGHT)
    box(
        420,
        63,
        362,
        57,
        "Validation  ·  505",
        "All validation images for checkpoint selection",
        LIGHT,
    )
    for x in [199, 601]:
        down(x, 120, 146)
    box(
        18,
        146,
        764,
        55,
        "1   Representation and resolution     →     2   Backbones     →     3   SEEDRA and controls",
        "Rank checkpoints by joint macro-F1, then exact accuracy, then earlier epoch",
    )
    down(400, 201, 226)
    box(
        18,
        226,
        764,
        47,
        "4   Optional matched-budget optimization      →      5   Selected additional seeds",
        fill=LIGHT,
    )
    down(208, 273, 302)
    arrow((600, 273), (600, 302), dashed=True)
    box(
        18,
        302,
        380,
        53,
        "Freeze selections and checkpoints",
        "Separate explicit authorization required",
        BLACK,
    )
    box(
        420,
        302,
        362,
        53,
        "Optional temperature fit",
        "Reuse selection validation after model choice",
        size=11.6,
    )
    down(208, 355, 378)
    arrow((420, 329), (398, 329), dashed=True)
    box(
        18,
        378,
        764,
        40,
        "6   Confirmatory  ·  758 images in 484 groups   /   report raw probabilities by default",
        fill=MID,
    )
    finish("07-evaluation")


if __name__ == "__main__":
    for plot in (dataset, preprocessing, architecture, residual, regions, attention, protocol):
        plot()
