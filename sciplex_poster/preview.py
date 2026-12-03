"""Approximate render of the CMU poster (the canvas artboard Main.dc.html) with PIL, to check fit, alignment
and legibility where no browser is available. Liberation Sans stands in for Open Sans, scaled by
WIDTH_FUDGE (Open Sans is wider). Layout numbers mirror the artboard's inline styles.

usage: python -I sciplex_poster/preview.py results/poster/poster_mockup.png
"""
import sys
from PIL import Image, ImageDraw, ImageFont

FIG = "/zfsauton2/home/yixiz/vc_wrf/results/poster/fig/"
FONTS = "/zfsauton/scratch/yixiz/envs/fonts/liberation/"
WIDTH_FUDGE = 1.07
RED, DARK_RED, GREY, RULE, IRON = (196, 18, 48), (148, 17, 32), (68, 68, 68), (224, 224, 224), (109, 110, 113)
W, H = 4608, 3456
HEADER, TOP_PAD, FOOTER = 300, 44, 70
BODY_TOP, BODY_BOTTOM = HEADER + TOP_PAD, H - FOOTER


def font(size, bold=False):
    return ImageFont.truetype(FONTS + ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"),
                              int(round(size * WIDTH_FUDGE)))


def wrap(d, text, f, width, first=0):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width - (first if not lines else 0):
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def text(d, x, y, width, s, size, lh, bold=False, color=(0, 0, 0), draw=True, bullet=False, first=0):
    """first: extra indent of the first line only (room for a tag drawn before it)."""
    f = font(size, bold)
    ind = 44 if bullet else 0
    lines = wrap(d, s, f, width - ind, first)
    if draw:
        for i, ln in enumerate(lines):
            if bullet and i == 0:
                d.text((x + 8, y), "•", font=f, fill=color)
            d.text((x + ind + (first if i == 0 else 0), y + i * size * lh), ln, font=f, fill=color)
    return len(lines) * size * lh


H2 = 150  # section heading block: section name, takeaway line, red rule


def centred(d, x, w, y, s, f, color):
    """One line of text centred in [x, x + w]; the text must fit on one line."""
    tw = d.textlength(s, font=f)
    assert tw <= w, f"heading does not fit on one line: {s}"
    d.text((x + (w - tw) / 2, y), s, font=f, fill=color)


def h2(d, x, y, w, name, line):
    """Section heading, centred: the section's name large in red, its one-line takeaway smaller below."""
    centred(d, x, w, y, name, font(60, True), RED)
    centred(d, x, w, y + 60 * 1.15 + 8, line, font(36), GREY)
    d.rectangle([x, y + H2 - 5, x + w, y + H2], fill=RED)
    return H2


def tag(d, x, y, label, main=False):
    """Pill naming a panel's role, drawn at the start of its title line; returns the width it takes."""
    f = font(24, True)
    s = label.upper()
    pad, h = 12, 38
    bw = d.textlength(s, font=f) + 2 * pad
    box = [x, y + 5, x + bw, y + 5 + h]
    if main:
        d.rounded_rectangle(box, 8, fill=RED)
    else:
        d.rounded_rectangle(box, 8, fill="white", outline=IRON, width=3)
    d.text((x + pad, y + 5 + h / 2), s, font=f, fill="white" if main else IRON, anchor="lm")
    return bw + 16


def paste(img, fname, x, y, w, frac=1.0):
    im = Image.open(FIG + fname).convert("RGB")
    iw = round(w * frac)
    ih = round(iw * im.height / im.width)
    img.paste(im.resize((iw, ih), Image.LANCZOS), (int(x + (w - iw) / 2), int(y)))
    return ih


def fig_block(img, d, x, y, w, label, title, fname, frac=1.0):
    first = tag(d, x, y, label, main=label.lower().startswith("main")) if label else 0
    h = text(d, x, y, w, title, 38, 1.25, True, first=first) + 12
    return h + paste(img, fname, x, y + h, w, frac)


img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
d.rectangle([0, 0, W, HEADER], fill=RED)
d.rectangle([0, HEADER - 10, W, HEADER], fill=DARK_RED)
ty = 40 + text(d, 72, 40, 3800, "Population-Aware Flow Matching for Single-Cell", 88, 1.08, True, "white")
ty += text(d, 72, ty, 3800, "Drug Responses at Unseen Doses and Drugs", 88, 1.08, True, "white") + 14
d.text((72, ty), "Yixi Zhao, Aditya Motwani, Yujue Wang   ·   Carnegie Mellon University", font=font(36), fill="white")
d.rectangle([W - 72 - 560, 70, W - 72, 220], outline="white", width=3)

# left column: motivation (task + evidence), then method A and B ----------------------------------
x, w = 72, 1384
y = BODY_TOP + h2(d, x, BODY_TOP, w, "Motivation", "Generators lose to a learning-free baseline") + 28
y += text(d, x, y, w, "Task: from control cells, generate the cells of a condition never measured: an unseen dose or an unseen drug.", 36, 1.4)


def rule(y):
    y += 28
    d.rectangle([x, y, x + w, y + 2], fill=RULE)
    return y + 2 + 28


y = rule(y)
y += fig_block(img, d, x, y, w, None, "Pooling the cells of the two neighbouring doses beats every generator",
               "00_motivation.png")
y += 56
y += h2(d, x, y, w, "Method", "Learn each condition as a whole") + 28
for i, (title, eq, eqf, mat, matf) in enumerate([
        ("A. A condition’s average response is 20 numbers", "m3_eq_embedding.png", 0.70, "m1_embedding_matrices.png", 0.52),
        ("B. Single cells are noisy; their average is the response", "m4_eq_grouped.png", 0.70, "m2_grouped_velocity.png", 0.48)]):
    if i:
        y = rule(y)
    y += text(d, x, y, w, title, 38, 1.25, True) + 6
    y += 4 + paste(img, eq, x, y + 4, w, eqf) + 6 + 6
    y += 4 + paste(img, mat, x, y + 4, w, matf)
report = [f"left: content ends {y:.0f} (limit {BODY_BOTTOM})"]

# right grid: columns = settings, rows aligned ----------------------------------------------------
gx = 72 + 1384 + 40
cols = [(gx + 3 + 40, 1457), (gx + 1540 + 3 + 40, 1457)]
for cx in (gx, gx + 1540):
    d.rectangle([cx, BODY_TOP, cx + 2, BODY_BOTTOM - 20], fill=RULE)
y = BODY_TOP
for (cx, cw), (name, line) in zip(cols, [("Result 1: Unseen doses", "Generated cells now follow the dose"),
                                         ("Result 2: Unseen drugs", "Modest gains on both datasets")]):
    h2(d, cx, y, cw, name, line)
y += H2 + 28
FRAC = 0.90  # metric plots: share of the column width (case studies use the full width)
rows = [
    [("Main", "Ours carries 85% of the dose response (CellFlow 50%)", "01_dose_gain.png", FRAC),
     ("Main", "Lowest error of all retrained models on all 9 metrics", "07_sciplex_unseen_drugs.png", FRAC)],
    [("Case study", "CUDC-907 at a held-out 100 nM: Ours lands on the cells", "12_case_dose.png", 1.0),
     ("Case study", "Tanespimycin in K562: baselines stay near vehicle", "12_case_drug.png", 1.0)],
    [("Per-metric breakdown", "Best generator on 7 of 12 metrics, not on DE genes", "03_heldout_dose_metrics.png", FRAC),
     ("Second dataset", "Tahoe-100M: lowest on 7 of 10, not DE-gene RMSE", "09_tahoe_unseen_drugs.png", FRAC)],
    [("Second dataset", "Tahoe-100M: lowest of all four models on all 10 metrics", "08_tahoe_heldout_dose.png", FRAC),
     None],
]
take = ["Real cells from neighbouring doses beat every existing generator, on every metric.",
        "Learning the whole condition makes the generator follow dose.",
        "Unseen doses: best generator on most metrics, but not on DE genes.",
        "Unseen drugs: gains are modest. Finding the right analogue drug is the bottleneck."]
for r, row in enumerate(rows):
    if r:
        cx, cw = cols[0]
        d.rectangle([cx, y, cx + cw, y + 2], fill=RULE)
        if row[1] is not None:
            d.rectangle([cols[1][0], y, cols[1][0] + cols[1][1], y + 2], fill=RULE)
        y += 2 + 28
    hs = []
    for (cx, cw), b in zip(cols, row):
        if b is not None:
            hs.append(fig_block(img, d, cx, y, cw, *b))
        else:  # takeaways in the free slot
            ty = y - 30
            d.rectangle([cx, ty, cx + cw, ty + 5], fill=RED)
            ty += 5 + 22
            d.text((cx, ty), "Takeaways", font=font(44, True), fill=RED)
            ty += 44 * 1.2 + 16
            for t in take:
                ty += text(d, cx, ty, cw, t, 36, 1.4, bullet=True) + 16
            hs.append(ty - y)
    y += max(hs) + (28 if r < len(rows) - 1 else 0)
report.append(f"right grid: content ends {y:.0f} (limit {BODY_BOTTOM})")

d.rectangle([72, BODY_BOTTOM, W - 72, BODY_BOTTOM + 3], fill=RULE)
d.text((72, BODY_BOTTOM + 14), "Baselines retrained here unless marked “published” (DOLORIS, ICLR 2026). DE genes: top 20/40 "
       "differentially expressed genes. Error bars: 95% bootstrap CI over conditions. Dose gain: 9 validation drugs. "
       "Data: sci-Plex 3 (Srivatsan et al., 2020); Tahoe-100M (Zhang et al., 2025). Panels show sci-Plex 3 unless "
       "marked Tahoe-100M; case studies are best cases picked by a fixed rule.", font=font(24), fill=IRON)
out = sys.argv[1]
img.save(out)
img.resize((W // 2, H // 2), Image.LANCZOS).save(out.replace(".png", "_half.png"))
print("\n".join(report))
