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
HEADER, TOP_PAD, FOOTER = 300, 44, 100
BODY_TOP, BODY_BOTTOM = HEADER + TOP_PAD, H - FOOTER


def font(size, bold=False, italic=False):
    name = "LiberationSans-" + {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic",
                                (True, True): "BoldItalic"}[(bold, italic)]
    return ImageFont.truetype(FONTS + name + ".ttf", int(round(size * WIDTH_FUDGE)))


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


H2 = 95  # section heading block: section name, red rule


def centred(d, x, w, y, s, f, color):
    """One line of text centred in [x, x + w]; the text must fit on one line."""
    tw = d.textlength(s, font=f)
    assert tw <= w, f"heading does not fit on one line: {s}"
    d.text((x + (w - tw) / 2, y), s, font=f, fill=color)


def h2(d, x, y, w, name):
    """Section heading, centred: the section's name large in red over a red rule."""
    centred(d, x, w, y, name, font(60, True), RED)
    d.rectangle([x, y + H2 - 5, x + w, y + H2], fill=RED)
    return H2


def tag(d, x, y, label):
    """Run-in label naming a panel's role, in red italic before its bold title; returns the width it takes."""
    f = font(38, italic=True)
    d.text((x, y), label, font=f, fill=RED)
    return d.textlength(label, font=f) + 18


def paste(img, fname, x, y, w, frac=1.0):
    im = Image.open(FIG + fname).convert("RGB")
    iw = round(w * frac)
    ih = round(iw * im.height / im.width)
    img.paste(im.resize((iw, ih), Image.LANCZOS), (int(x + (w - iw) / 2), int(y)))
    return ih


def fig_block(img, d, x, y, w, label, title, fname, frac=1.0):
    first = tag(d, x, y, label) if label else 0
    h = text(d, x, y, w, title, 38, 1.25, True, first=first) + 12
    return h + paste(img, fname, x, y + h, w, frac)


img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
d.rectangle([0, 0, W, HEADER], fill=RED)
d.rectangle([0, HEADER - 10, W, HEADER], fill=DARK_RED)
# title block centred on the poster's midline; CMU wordmark (white, from brand.cmu.edu) at the right
ty = 24
for ln in ["Response-Conditioned Flow Matching for", "Single-Cell Perturbation Prediction"]:
    centred(d, 0, W, ty, ln, font(80, True), "white")
    ty += 80 * 1.08
ty += 10
for ln in ["Yixi Zhao, Aditya Motwani, Yujue Wang", "Carnegie Mellon University"]:
    centred(d, 0, W, ty, ln, font(34), "white")
    ty += 34 * 1.25
logo = Image.open(FIG + "cmu_wordmark_white.png")
lh = 200
logo = logo.resize((round(logo.width * lh / logo.height), lh), Image.LANCZOS)
img.paste(logo, (W - 72 - logo.width, (HEADER - 10 - lh) // 2), logo)

# left column: motivation (task + evidence), then method A and B ----------------------------------
x, w = 72, 1384
y = BODY_TOP + h2(d, x, BODY_TOP, w, "Motivation") + 28
y += text(d, x, y, w, "Task: From control cells, generate the cells of a held-out dose or unseen drug.", 36, 1.4)


def rule(y):
    y += 28
    d.rectangle([x, y, x + w, y + 2], fill=RULE)
    return y + 2 + 28


y = rule(y)
y += fig_block(img, d, x, y, w, None, "Pilot study: error at 17 held-out doses of sci-Plex 3",
               "00_motivation.png")
y += 12 + text(d, x, y + 12, w, "Unseen drugs (sci-Plex 3): MMD² of retrained CellFlow 0.091, of vehicle cells (no effect) 0.090.", 30, 1.3)
y += 40
y += h2(d, x, y, w, "Method") + 28
y += text(d, x, y, w, "Idea: Condition-level input (A) and loss term (B) for flow matching.", 36, 1.4)
y = rule(y)
report = []
MEAN_FRAC = 0.88  # m2_mean_check: share of the column width
for i, (title, eq, eqf, figs) in enumerate([
        ("A. Condition response embedding", "m3_eq_embedding.png", 1.0,
         [("Case study", "Predicted vs measured mean shift at two held-out doses", "m2_mean_check.png", MEAN_FRAC)]),
        ("B. Grouped velocity matching", "m4_eq_grouped.png", 1.0, [])]):
    if i:
        y = rule(y)
    y += text(d, x, y, w, title, 38, 1.25, True) + 6
    eq_top = y + 4
    y += 4 + paste(img, eq, x, eq_top, w, eqf) + 6 + 6
    if eq == "m3_eq_embedding.png":  # the matrices sit in the slot under v_theta, right of the unseen-drug box
        import json
        sl = json.load(open(FIG + "m3_eq_embedding.json"))
        eqw = round(w * eqf)
        eqh = round(eqw * Image.open(FIG + eq).height / Image.open(FIG + eq).width)
        ex = x + (w - eqw) / 2
        sx, sy, sb = ex + sl["slot_left"] * eqw, eq_top + sl["slot_top"] * eqh, eq_top + sl["slot_bottom"] * eqh
        mat = Image.open(FIG + "m1_embedding_matrices_tall.png").convert("RGB")
        mw = round(x + w - sx)
        mh = round(mw * mat.height / mat.width)
        if mh > sb - sy:  # fit the slot's height instead
            mh = round(sb - sy)
            mw = round(mh * mat.width / mat.height)
        img.paste(mat.resize((mw, mh), Image.LANCZOS), (int(x + w - mw), int(sb - mh)))
        report.append(f"matrices: {mw}x{mh} px in slot {x + w - sx:.0f}x{sb - sy:.0f}")
    for label, ftitle, fname, figf in figs:
        if ftitle:
            y += 8 + fig_block(img, d, x, y + 8, w, label, ftitle, fname, figf)
        else:
            y += 4 + paste(img, fname, x, y + 4, w, figf)
report.insert(0, f"left: content ends {y:.0f} (limit {BODY_BOTTOM})")

# right grid: columns = settings, rows aligned ----------------------------------------------------
gx = 72 + 1384 + 40
cols = [(gx + 3 + 40, 1457), (gx + 1540 + 3 + 40, 1457)]
for cx in (gx, gx + 1540):
    d.rectangle([cx, BODY_TOP, cx + 2, BODY_BOTTOM - 20], fill=RULE)
y = BODY_TOP
for (cx, cw), name in zip(cols, ["Result 1: Held-out doses", "Result 2: Unseen drugs"]):
    h2(d, cx, y, cw, name)
y += H2 + 28
FRAC = 0.90  # metric plots: share of the column width (case studies use the full width)
rows = [
    [("Main", "Dose gain on 9 validation drugs", "01_dose_gain.png", FRAC),
     ("Main", "sci-Plex 3: errors on 9 unseen drugs", "07_sciplex_unseen_drugs.png", FRAC)],
    [("Case study", "CUDC-907 at held-out 100 nM, PC1 of all genes", "12_case_dose.png", 1.0),
     ("Case study", "Tanespimycin 10 µM in K562, PC1 of drug responses", "12_case_drug.png", 1.0)],
    [("Per-metric breakdown", "sci-Plex 3: held-out doses", "03_heldout_dose_metrics.png", FRAC),
     ("Second dataset", "Tahoe-100M: unseen drugs", "09_tahoe_unseen_drugs.png", 0.96)],
    [("Second dataset", "Tahoe-100M: held-out doses", "08_tahoe_heldout_dose.png", 0.90),
     None],
]
take = ["Pooled cells of the neighbouring doses: lower error than CellFlow, chemCPA and DOLORIS on all 12 metrics.",
        "Median dose gain: 0.85 for Ours, 0.50 for CellFlow, 0.34 for chemCPA.",
        "Held-out doses: lowest error among generators on 7/12 metrics (sci-Plex 3) and 10/10 (Tahoe-100M); "
        "the mixture keeps a lower error on DE genes.",
        "Unseen drugs: lowest error among retrained models on 10/10 (sci-Plex 3) and 7/10 (Tahoe-100M); "
        "the top-DE-gene error stays near that of vehicle cells."]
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
            ty = y + 26  # new section in the column, as Method in the left column: heading over a red rule
            ty += h2(d, cx, ty, cw, "Takeaways") + 28
            for t in take:
                ty += text(d, cx, ty, cw, t, 36, 1.4, bullet=True) + 16
            hs.append(ty - y)
    y += max(hs) + (28 if r < len(rows) - 1 else 0)
report.append(f"right grid: content ends {y:.0f} (limit {BODY_BOTTOM})")

d.rectangle([72, BODY_BOTTOM, W - 72, BODY_BOTTOM + 3], fill=RULE)
foot = ["Baselines retrained here unless marked “published” (DOLORIS, ICLR 2026). DE20/DE40: top 20/40 differentially "
        "expressed genes. Dose gain: 9 validation drugs, also used for model selection. Panels show sci-Plex 3 unless marked Tahoe-100M.",
        "Metric plots: mean error over conditions, one log axis per metric, Ours' value on top; bars: 95% bootstrap CI. "
        "Case studies: best cases by a fixed rule. Ours on unseen drugs and Tahoe-100M includes a calibration that "
        "reads vehicle cells only.",
        "trainMean (scPerturBench's reference, not a trained model): cells sampled around the training-mean response "
        "with control spread. Data: sci-Plex 3 (Srivatsan et al., 2020); Tahoe-100M (Zhang et al., 2025). "
        "Code: github.com/Zyxleo123/RCFM"]
for i, ln in enumerate(foot):
    assert d.textlength(ln, font=font(22)) <= W - 144, f"footer line too long: {ln}"
    d.text((72, BODY_BOTTOM + 10 + i * 28), ln, font=font(22), fill=IRON)
out = sys.argv[1]
img.save(out)
img.convert("RGB").save(out.replace(".png", ".pdf"), resolution=W / 48)  # 48 x 36 in page
img.resize((W // 2, H // 2), Image.LANCZOS).save(out.replace(".png", "_half.png"))
print("\n".join(report))
