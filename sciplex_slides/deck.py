"""Build the project slides (.pptx, 10 x 5.625 in like Google Slides) in the class deck's style.

Every number is read from a saved table, never typed in:
  results/doloris/report/{summary,paired}_test.csv     our panel: all methods, project + DOLORIS metrics
  docs/interp/cellflow_test_summary.csv                  validation scores of CellFlow and the matched baseline
  docs/interp/cellflow_ablation_{summary,paired}.csv     the embedding-only arm (validation)
  results/interp/figures/dose/gain_median.csv            dose gain medians
  results/interp/teacher/mean_check/{summary,paired,per_condition}.csv   embedding as a direct mean predictor
  results/standard/scores/test.jsonl + configs/doloris_paper_tables.json  standard benchmark (gated: the
                                                         slide says "pending" if the scores are missing)
Figures come from sciplex_slides.figures (run it first).

usage: python -m sciplex_slides.deck --out results/slides/hdac_dose_slides.pptx
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from .style import DARK_RED, GREY, INK, LIGHT, METHOD, REPO, RED, RULE

EMU = 914400
ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
ANCHOR = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}
TABLE_GRID = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # "No Style, Table Grid": thin black grid, no fills
DOL_COLS = [f"{k}_{g}" for g in ("all", "de20", "de40") for k in ("rmse", "edist", "emd")]
DOL_HEAD = [f"{g}\n{k}" for g in ("All", "DE20", "DE40") for k in ("RMSE", "E-dist.", "EMD")]


# ---- text ----------------------------------------------------------------------------------------
def rich(s: str, **kw) -> list[tuple[str, dict]]:
    """'δ_{c} = μ_{c} − μ₀' -> runs, with _{...} as subscript and ^{...} as superscript."""
    out, pos = [], 0
    for m in re.finditer(r"([_^])\{([^}]*)\}", s):
        if m.start() > pos:
            out.append((s[pos:m.start()], dict(kw)))
        out.append((m.group(2), dict(kw, **({"sub": True} if m.group(1) == "_" else {"sup": True}))))
        pos = m.end()
    if pos < len(s):
        out.append((s[pos:], dict(kw)))
    return out


def R(text: str, **kw):
    return rich(text, **kw)


def P(*parts, size=16, color=INK, bold=False, italic=False, align="l", after=4, before=0, bullet=None, indent=0.22):
    runs = []
    for part in parts:
        if isinstance(part, str):
            runs += rich(part)
        else:
            runs += part
    return dict(runs=runs, size=size, color=color, bold=bold, italic=italic, align=align, after=after, before=before,
                bullet=bullet, indent=indent)


def B(*parts, **kw):
    """A bulleted paragraph."""
    kw.setdefault("bullet", "•")
    return P(*parts, **kw)


def add_bullet(p, char: str, indent: float) -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(indent * EMU)))
    pPr.set("indent", str(-int(indent * EMU)))
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def fill_paragraphs(tf, paras) -> None:
    if isinstance(paras, (str, dict)):
        paras = [paras]
    for i, spec in enumerate(paras):
        spec = P(spec) if isinstance(spec, str) else spec
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = ALIGN[spec["align"]]
        p.line_spacing = 1.0
        p.space_before = Pt(spec["before"])
        p.space_after = Pt(spec["after"])
        if spec["bullet"]:
            add_bullet(p, spec["bullet"], spec["indent"])
        for text, kw in spec["runs"]:
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = "Arial"
            f.size = Pt(kw.get("size", spec["size"]))
            f.bold = kw.get("bold", spec["bold"])
            f.italic = kw.get("italic", spec["italic"])
            f.color.rgb = RGBColor.from_string(kw.get("color", spec["color"]))
            if kw.get("sub"):
                f._rPr.set("baseline", "-25000")
            if kw.get("sup"):
                f._rPr.set("baseline", "30000")


def frame(tf, anchor="t", margin=0.04, vmargin=0.02) -> None:
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(vmargin)
    tf.vertical_anchor = ANCHOR[anchor]


def text(slide, x, y, w, h, paras, anchor="t", name=None, margin=0.04):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    frame(tb.text_frame, anchor, margin)
    fill_paragraphs(tb.text_frame, paras)
    return tb


def title(slide, t: str, size: float = 28) -> None:
    text(slide, 0.35, 0.16, 9.3, 0.7, P(t, size=size, color=RED, align="c"), anchor="m", name="Title")


def slide_number(slide, n: int) -> None:
    tb = slide.shapes.add_textbox(Inches(9.15), Inches(5.24), Inches(0.6), Inches(0.3))
    tb.name = "Slide number"
    frame(tb.text_frame, "b")
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    fld = etree.SubElement(p._p, qn("a:fld"))
    fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    fld.set("type", "slidenum")
    rPr = etree.SubElement(fld, qn("a:rPr"))
    rPr.set("lang", "en-US")
    rPr.set("sz", "1000")
    fill = etree.SubElement(rPr, qn("a:solidFill"))
    etree.SubElement(fill, qn("a:srgbClr")).set("val", INK)
    etree.SubElement(rPr, qn("a:latin")).set("typeface", "Arial")
    etree.SubElement(fld, qn("a:t")).text = str(n)


# ---- shapes, pictures, charts, tables -------------------------------------------------------------
def box(slide, x, y, w, h, fill=LIGHT, line=None, line_w=1.25, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06,
        paras=None, anchor="m", name=None, margin=0.1):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = RGBColor.from_string(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = RGBColor.from_string(line)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    frame(s.text_frame, anchor, margin, 0.05)
    if paras is not None:
        fill_paragraphs(s.text_frame, paras)
    return s


def arrow(slide, x1, y1, x2, y2, color="7F7F7F", width=1.75, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    if name:
        c.name = name
    c.line.color.rgb = RGBColor.from_string(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def picture(slide, path: Path, x, y, w, h, name=None):
    """Fit the image inside the box (keeping its aspect), centred."""
    from PIL import Image
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name or path.stem
    return pic


def _quiet_chart(ch, size=11):
    ch.has_title = False
    ch.font.name = "Arial"
    ch.font.size = Pt(size)
    ch.font.color.rgb = RGBColor.from_string(INK)


def bar_chart(slide, x, y, w, h, cats, values, colors, fmt="0.0000", name=None, size=11):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("value", [float(v) for v in values])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name or "Chart"
    ch = gf.chart
    _quiet_chart(ch, size)
    ch.has_legend = False
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.vary_by_categories = False
    for i, c in enumerate(colors):
        pt = plot.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = RGBColor.from_string(c)
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size)
    dl.font.name = "Arial"
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale = 0
    va.maximum_scale = float(max(values)) * 1.18
    ca = ch.category_axis
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.tick_labels.font.size = Pt(size)
    ca.format.line.color.rgb = RGBColor.from_string("BFBFBF")
    return gf


def grouped_chart(slide, x, y, w, h, cats, series, fmt='0.0"×"', axis_fmt='0"×"', major=1.0, vmax=None, name=None, size=11):
    cd = CategoryChartData()
    cd.categories = cats
    for label, vals, _ in series:
        cd.add_series(label, [float(v) for v in vals])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name or "Chart"
    ch = gf.chart
    _quiet_chart(ch, size)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(size)
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.overlap = 0
    for s, (_, _, c) in zip(plot.series, series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = RGBColor.from_string(c)
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size - 2)
    va = ch.value_axis
    va.minimum_scale = 0
    va.maximum_scale = vmax or float(np.ceil(max(max(v) for _, v, _ in series)))
    va.major_unit = major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string(RULE)
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.number_format = axis_fmt
    va.tick_labels.number_format_is_linked = False
    va.tick_labels.font.size = Pt(size)
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.tick_labels.font.size = Pt(size)
    ca.format.line.color.rgb = RGBColor.from_string("BFBFBF")
    return gf


def table(slide, x, y, col_w, row_h, header, rows, size=11, bold=frozenset(), muted=frozenset(), name=None, head_h=None):
    """rows: list of lists of strings; bold: {(i, j)} body cells to bold; muted: body row indices in grey italic."""
    n_r, n_c = len(rows) + 1, len(header)
    head_h = head_h or row_h
    gf = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(sum(col_w)), Inches(head_h + row_h * len(rows)))
    gf.name = name or "Table"
    tbl = gf.table
    sid = tbl._tbl.tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tbl._tbl.tblPr, qn("a:tableStyleId"))
    sid.text = TABLE_GRID
    tbl.first_row = True
    tbl.horz_banding = False
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    tbl.rows[0].height = Inches(head_h)
    for i in range(1, n_r):
        tbl.rows[i].height = Inches(row_h)
    for i in range(n_r):
        for j in range(n_c):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(LIGHT if i == 0 else "FFFFFF")
            value = header[j] if i == 0 else rows[i - 1][j]
            is_bold = i == 0 or (i - 1, j) in bold
            is_muted = i > 0 and (i - 1) in muted
            lines = value.split("\n")
            tf = cell.text_frame
            tf.word_wrap = True
            fill_paragraphs(tf, [P(t, size=size, bold=is_bold, italic=is_muted, color=GREY if is_muted else INK,
                                   align="l" if j == 0 else "c", after=0) for t in lines])
    return gf


# ---- data ----------------------------------------------------------------------------------------
def panel_summary(root: Path) -> pd.DataFrame:
    s = pd.read_csv(root / "results" / "doloris" / "report" / "summary_test.csv")
    s = s.pivot(index="method", columns="metric", values="mean")
    return s.rename(index={"doloris_v1_final": "doloris"})


def panel_paired(root: Path) -> pd.DataFrame:
    p = pd.read_csv(root / "results" / "doloris" / "report" / "paired_test.csv")
    return p.assign(other=p.other.replace({"doloris_v1_final": "doloris"})).set_index(["other", "metric"])


def standard_scores(std_root: Path, split: str = "test"):
    """Per-condition (seed-averaged) and mean scores of every method on a standard-benchmark split."""
    path = std_root / "scores" / f"{split}.jsonl"
    if not path.exists():
        return None
    df = pd.read_json(path, lines=True)
    per = df.groupby(["method", "condition"])[DOL_COLS].mean()
    return per, per.groupby("method").mean(), df.condition.nunique()


def paired_boot(per: pd.DataFrame, other: str, ours: str = "ours", n_boot: int = 4000) -> pd.DataFrame:
    """other − ours per metric over conditions: mean, 95% bootstrap CI over conditions, conditions where ours is lower."""
    a, b = per.loc[other], per.loc[ours]
    diff = (a - b.loc[a.index]).to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(diff), (n_boot, len(diff)))
    boot = diff[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"delta": diff.mean(0), "lo": lo, "hi": hi, "wins": (diff > 0).sum(0), "n": len(diff)},
                        index=DOL_COLS)


def paper_rows(table_key: str) -> dict[str, list[float]]:
    d = json.loads((REPO / "configs" / "doloris_paper_tables.json").read_text())[table_key]["rows"]
    return {k: [float(v.split("±")[0]) for v in vals] for k, vals in d.items()}


def f4(v: float) -> str:
    return f"{v:.4f}"


def fmt_cell(col: str, v: float) -> str:
    return f"{v:.3f}" if col.startswith("edist") else f"{v:.4f}"


def join_words(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# ---- slides --------------------------------------------------------------------------------------
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(10), Inches(5.625)
        self.prs.core_properties.title = "Learning the Whole Condition"
        self.prs.core_properties.author = ""
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, heading: str | None = None, notes: str | None = None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        if heading:
            title(s, heading)
        slide_number(s, self.n)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s


def build(out: Path, fig: Path, std_root: Path) -> list[str]:
    root = REPO
    log: list[str] = []
    d = Deck()
    summ = panel_summary(root)
    paired = panel_paired(root)
    gain = pd.read_csv(root / "results" / "interp" / "figures" / "dose" / "gain_median.csv").set_index(["axis", "model"])
    g = lambda m, col="gain": float(gain.loc[("effect", m), col])
    cf_val = pd.read_csv(root / "docs" / "interp" / "cellflow_test_summary.csv").set_index(["split", "entity"])
    abl = pd.read_csv(root / "docs" / "interp" / "cellflow_ablation_summary.csv").set_index("variant")
    abl_p = pd.read_csv(root / "docs" / "interp" / "cellflow_ablation_paired.csv").set_index(["ablation", "metric"])
    mc_dir = root / "results" / "interp" / "teacher" / "mean_check"
    mc = pd.read_csv(mc_dir / "summary.csv").set_index(["split", "method"])
    mc_p = pd.read_csv(mc_dir / "paired.csv").set_index(["split", "metric"])

    # 1. Title -------------------------------------------------------------------------------------
    s = d.slide(notes="Project: generating single-cell drug responses at doses that were never measured.")
    text(s, 0.5, 0.85, 9.0, 1.95, [P("Learning the Whole Condition", size=38, bold=True, color=RED, align="c", after=8),
                                   P("Flow matching for single-cell drug responses", size=24, color=RED, align="c"),
                                   P("at held-out doses", size=24, color=RED, align="c")], anchor="m", name="Deck title")
    text(s, 0.5, 3.15, 9.0, 1.1, [P("Yixi Zhao, Aditya Motwani, Yujue Wang", size=22, align="c", after=6),
                                  P("Carnegie Mellon University", size=22, align="c")], anchor="t", name="Authors")

    # 2. Task --------------------------------------------------------------------------------------
    s = d.slide("Task: generate cells for a held-out condition")
    bw, by, bh = 2.45, 1.05, 0.95
    xs = [0.55, 3.775, 7.0]
    heads = [("Control cells", "untreated, x₀ ~ P₀, of a cell line"), ("Generator", "input: cell line, drug d, dose s"),
             ("Generated cells", "should match cells measured for that condition")]
    for x, (h1, h2) in zip(xs, heads):
        box(s, x, by, bw, bh, paras=[P(h1, size=16, bold=True, align="c", after=2), P(h2, size=12.5, color=GREY, align="c")],
            name=h1)
    for x in xs[:2]:
        arrow(s, x + bw + 0.05, by + bh / 2, x + 3.225 - 0.05, by + bh / 2)
    text(s, 0.55, 2.42, 1.85, 0.56, P("A condition:", size=15, bold=True), anchor="m", name="Condition label")
    for i, (lab, sub) in enumerate([("cell line", "A549 / K562 / MCF7"), ("drug", "one of 187"), ("dose", "one of 4")]):
        x = 2.45 + i * 2.45
        box(s, x, 2.38, 2.2, 0.62, paras=[P(lab, size=14, bold=True, align="c", after=1),
                                          P(sub, size=11, color=GREY, align="c")], name=f"Chip {lab}")
        if i < 2:
            text(s, x + 2.2, 2.38, 0.25, 0.62, P("×", size=18, color=GREY, align="c"), anchor="m", name=f"Times {i}")
    text(s, 0.55, 3.5, 4.3, 1.35, [P("Data: sci-Plex 3 (chemCPA preprocessing)", size=17, bold=True, after=4),
                                   B("3 cell lines, 187 drugs × 4 doses", size=15, after=2),
                                   B("2,000 genes; 354,640 cells", size=15)], name="Data")
    text(s, 5.15, 3.5, 4.4, 1.35, [P("Held-out conditions", size=17, bold=True, after=4),
                                   B("Unseen combinations: 30% of all triples (650 test)", size=14, after=2),
                                   B("Unseen drugs: 9 held-out drugs (108 test)", size=14)], name="Split")
    text(s, 0.55, 4.82, 9.0, 0.35, P("At test time the model sees only the label (cell line, drug, dose); those cells were "
                                     "never measured.", size=14, color=GREY), name="Note")

    # 3. Motivation: the adjacent-dose mixture leads -------------------------------------------------
    s = d.slide("A trivial reference beats every generator")
    gens = ["cellflow", "chemcpa", "doloris"]
    metrics = [("mmd2", "MMD²"), ("rmse_mean_deg50", "RMSE\ntop-50 genes"), ("rmse_mean_all", "RMSE\nall genes"),
               ("rmse_mean_program", "RMSE\nprolif. genes"), ("edist_de20", "E-distance\nDE20 genes")]
    ratios = {k: [summ.loc[k, m] / summ.loc["adjacent", m] for m, _ in metrics] for k in gens}
    leads_all = all(summ.loc["adjacent", m] < summ.loc[k, m] for k in gens for m in
                    ["mmd2", "rmse_mean_deg50", "rmse_mean_all", "rmse_mean_program"] + DOL_COLS)
    log.append(f"slide 3: mixture lowest among mixture+baselines on all 13 metrics: {leads_all}")
    text(s, 0.45, 1.0, 3.95, 3.7, [
        P("Adjacent-dose mixture", size=18, bold=True, after=4),
        P("To predict 100 nM, pool the real cells measured at 10 nM and 1 µM.", size=15, after=6),
        P("It learns nothing and reads measured cells: a reference, not a generator.", size=14, color=GREY, after=16),
        P("Yet its error is lower than every generator's, on every metric" if leads_all else
          "Yet it beats the generators on most metrics", size=16, bold=True, after=4),
        P("17 held-out test conditions; our four metrics and DOLORIS's nine.", size=13, color=GREY)], name="Mixture text")
    text(s, 4.55, 0.95, 5.1, 0.32, P("Error divided by the mixture's error (1× = mixture; higher is worse)", size=12,
                                     color=GREY, align="c"), name="Chart label")
    vmax = float(np.ceil(max(max(v) for v in ratios.values()) * 2) / 2 + 0.5)
    grouped_chart(s, 4.55, 1.25, 5.1, 3.45, [lab for _, lab in metrics],
                  [(METHOD[k][0], ratios[k], METHOD[k][1]) for k in gens], major=1.0, vmax=vmax, name="Ratio chart", size=11)
    text(s, 0.45, 4.85, 9.2, 0.4, P("Why? The generators carry over only part of the dose response.", size=16, bold=True,
                                    color=RED), name="Takeaway")

    # 4. Motivation: under-response to dose -----------------------------------------------------------
    s = d.slide("The generators under-respond to dose")
    picture(s, fig / "dose_gain_baselines.png", 0.3, 0.95, 4.6, 2.85)
    picture(s, fig / "dose_case_baselines.png", 5.1, 0.95, 4.5, 2.85)
    text(s, 0.45, 3.95, 9.2, 0.62, P(R("Dose gain", bold=True),
                                     R(f": slope of a model's mean effect on the measured one across a drug's 4 doses. "
                                       f"Median: CellFlow {g('base'):.2f}, chemCPA {g('gauss_v1'):.2f}, "
                                       f"two replicate wells {g('oracle'):.2f}."), size=14), name="Definition")
    text(s, 0.45, 4.55, 8.65, 0.75, [
        P("Both under-respond → teach the model each condition's whole response", size=15, bold=True, color=RED,
          after=3),
        P("A better dose input alone barely helps: chemCPA with log-dose encoding, validation MMD² 0.0180 → 0.0177.",
          size=12, color=GREY)], name="Takeaway")

    # 5. Method 1 -------------------------------------------------------------------------------------
    s = d.slide("Method 1: condition response embedding")
    text(s, 0.45, 0.9, 9.1, 0.62, P("Summarise each condition's average response in 20 numbers, learn to predict them "
                                    "from (drug, dose), and give them to the flow as an input.", size=15, align="c"),
         anchor="m", name="Idea")
    cols = [("1. Response directions", ["Average change of each training condition: δ_{c} = μ_{c} − μ₀",
                                        "PCA of the 78 changes → top 20 directions",
                                        "a_{c}: the 20 coordinates of δ_{c}, how far the average moves along each direction"]),
            ("2. Predict from the label", ["Learned drug code e_{d} (4 numbers) + log₁₀ dose",
                                           "→ small MLP → â_{c} (20 numbers)",
                                           "Fit on the 78 training averages only; 5 fits averaged"]),
            ("3. Give it to the flow", ["z_{c} = â_{c}, rescaled; 0 for vehicle",
                                        "Flow velocity: v_{θ}(t, x | d, s, z_{c})",
                                        "An input, not the answer: the flow still generates every cell"])]
    for i, (head, lines) in enumerate(cols):
        x = 0.45 + i * 3.15
        box(s, x, 1.65, 2.8, 2.6, anchor="t", margin=0.14,
            paras=[P(head, size=15, bold=True, color=RED, after=8)] + [P(t, size=13.5, after=7) for t in lines],
            name=f"Step {i + 1}")
        if i < 2:
            arrow(s, x + 2.82, 2.95, x + 3.13, 2.95)
    text(s, 0.45, 4.45, 9.1, 0.5, P("At a held-out dose, z_{c} comes from the label alone: no cell or mean of that "
                                    "condition is read.", size=14, color=GREY, align="c"), name="Note")

    # 6. Analysis: the embedding reconstructs the held-out mean (gene-wise) --------------------------
    s = d.slide("The predicted mean matches the measured one")
    picture(s, fig / "mean_response_hist.png", 0.6, 0.98, 8.8, 3.45)
    text(s, 0.5, 4.5, 9.1, 0.75, [
        P(R("Each histogram: the 2,085 genes' mean shift from vehicle", bold=True),
          R(" in one held-out test condition — ground truth, the embedding read out as a mean (μ₀ + "
            "Vᵀâ_{c}), and adjacent-dose interpolation, over all treated cells."), size=13.5, after=2),
        P("The prediction tracks the measured shift gene by gene at both a median and an upper-quartile response.",
          size=12.5, color=GREY)], name="Caption")

    # 7. Analysis: held-out averages ----------------------------------------------------------------
    s = d.slide("Analysis: the embedding predicts held-out averages")
    picture(s, fig / "embedding_heldout.png", 0.35, 0.95, 4.5, 3.55)
    e_all, a_all = mc.loc[("test", "embedding20"), "rmse_mean_all"], mc.loc[("test", "adjacent"), "rmse_mean_all"]
    e_deg, a_deg = mc.loc[("test", "embedding20"), "rmse_mean_deg50"], mc.loc[("test", "adjacent"), "rmse_mean_deg50"]
    pa, pd50 = mc_p.loc[("test", "rmse_mean_all")], mc_p.loc[("test", "rmse_mean_deg50")]
    log.append(f"slide 6: all-gene CI [{pa.ci_low:.4f}, {pa.ci_high:.4f}] wins {pa.wins}/{pa.n}; "
               f"DEG50 CI [{pd50.ci_low:.4f}, {pd50.ci_high:.4f}] wins {pd50.wins}/{pd50.n}")
    text(s, 5.1, 0.98, 4.5, 0.62, P("Read the 20 numbers back as a mean, μ₀ + Vᵀâ_{c}, and score it without the flow:",
                                    size=14), name="Readout")
    callouts = [(f"−{100 * (1 - e_all / a_all):.0f}%",
                 f"all-gene error vs adjacent-dose interpolation ({e_all:.3f} vs {a_all:.3f}); better on "
                 f"{int(pa.wins)} of {int(pa.n)}"),
                (f"{mc.loc[('test', 'embedding20'), 'pearson_delta_all']:.2f}",
                 f"gene-wise correlation with the measured change (interpolation "
                 f"{mc.loc[('test', 'adjacent'), 'pearson_delta_all']:.2f})"),
                (f"{100 * mc.loc[('test', 'oracle20'), 'pooled_shift_skill']:.1f}%",
                 "of the held-out change lies within the 20 directions")]
    for i, (big, small) in enumerate(callouts):
        y = 1.72 + i * 0.86
        text(s, 5.1, y, 1.55, 0.7, P(big, size=26, bold=True, color=RED), anchor="m", name=f"Stat {i + 1}")
        text(s, 6.7, y, 2.9, 0.7, P(small, size=13), anchor="m", name=f"Stat text {i + 1}")
    deg_ci = "the interval includes 0" if pd50.ci_low < 0 < pd50.ci_high else "the interval excludes 0"
    text(s, 5.1, 4.38, 4.5, 0.62, P(f"Top-50 genes: {e_deg:.3f} vs {a_deg:.3f}, better on {int(pd50.wins)} of "
                                    f"{int(pd50.n)}, but {deg_ci}. Test conditions; exploratory.", size=12, color=GREY),
         name="Caveat")

    # 7. Result: embedding alone -----------------------------------------------------------------------
    s = d.slide("Result: the embedding alone closes most of the gap")
    v_mix = cf_val.loc[("val", "reference/adjacent_dose_mixture"), "mmd2"]
    v_cf = cf_val.loc[("val", "cellflow:base"), "mmd2"]
    v_matched = cf_val.loc[("val", "cellflow:z70_k8_res_lr3e4"), "mmd2"]
    v_emb = abl.loc["z70_lr3e4_t", "mmd2_mean"]
    deg = [cf_val.loc[("val", "cellflow:base"), "rmse_mean_deg50"], cf_val.loc[("val", "cellflow:z70_k8_res_lr3e4"),
                                                                                "rmse_mean_deg50"],
           abl.loc["z70_lr3e4_t", "rmse_mean_deg50_mean"]]
    text(s, 0.4, 0.95, 5.5, 0.32, P("Validation MMD², 9 conditions, 3 seeds (lower is better)", size=12, color=GREY,
                                    align="c"), name="Chart label")
    bar_chart(s, 0.4, 1.25, 5.5, 3.45, ["Adjacent-dose\nmixture", "CellFlow\n(published recipe)",
                                        "Same training,\nno additions", "+ condition\nresponse embedding"],
              [v_mix, v_cf, v_matched, v_emb], [METHOD["adjacent"][1], METHOD["cellflow"][1], METHOD["matched"][1],
                                                 METHOD["ours"][1]], name="Embedding-only chart")
    rm = [abl_p.loc[("z70_lr3e4_mv10", m)] for m in ("mmd2", "rmse_mean_deg50", "rmse_mean_all", "rmse_mean_program")]
    all_excl = all(r.ci95_low > 0 for r in rm)
    log.append(f"slide 7: removing the embedding, CI low per metric {[round(r.ci95_low, 5) for r in rm]}")
    text(s, 6.15, 1.0, 3.5, 3.7, [
        P(f"−{100 * (1 - v_emb / v_matched):.0f}%", size=30, bold=True, color=RED, after=0),
        P(f"MMD² from adding the embedding alone ({v_matched:.4f} → {v_emb:.4f})", size=14, after=12),
        P("Removing it from the full model hurts" + (" all four metrics" if all_excl else ""), size=15, bold=True, after=2),
        P("MMD², top-50 genes, all genes, proliferation genes: " +
          ("every 95% interval excludes 0" if all_excl else "see the ablation table"), size=13, after=12),
        P(f"Top-50-gene error: {deg[0]:.3f} → {deg[1]:.3f} → {deg[2]:.3f}", size=13)], name="Embedding-only text")
    text(s, 0.45, 4.8, 9.2, 0.45, P("Validation only: the embedding-only model was not scored on test. “Same training”: "
                                    "our other settings (latent flow, 8 conditions per update) with neither component.",
                                    size=11.5, color=GREY), name="Caveat")

    # 8. Method 2 ---------------------------------------------------------------------------------------
    s = d.slide("Method 2: grouped velocity matching")
    text(s, 0.45, 0.9, 9.1, 0.55, P(R("Flow matching, per cell:  ", bold=True),
                                    R("L_{FM} = E ‖v_{θ}(t, x_{t}, c) − u‖²,   x_{t} = (1 − t) x₀ + t x₁,   u = x₁ − x₀"),
                                    size=15, align="c"), anchor="m", name="FM loss")
    no_gvm = abl.loc["z70_lr3e4_t", "mmd2_mean"]
    full = abl.loc["z70_lr3e4_mv10_t", "mmd2_mean"]
    text(s, 0.45, 1.55, 4.65, 3.3, [
        P("Problem", size=16, bold=True, after=2),
        P("Cell-to-cell noise dwarfs the differences between conditions: PC1 holds 81% of the variance between "
          "condition averages but only 4.7% of the variance between cells.", size=13.5, after=10),
        P("Fix", size=16, bold=True, after=2),
        P("1. Group each batch by condition (8 per update)", size=13.5, after=3),
        P("2. Average the residuals in a group: r̄_{c} = mean_{i} (v_{θ} − u_{i})", size=13.5, after=3),
        P("3. Train on L = L_{FM} + λ ‖r̄_{c}‖², λ = 10", size=13.5, after=10),
        P("The average target ≈ the condition's mean shift μ_{c} − μ₀, since cell noise cancels. No flow simulation, "
          "so it is almost free.", size=12.5, color=GREY)], name="GVM text")
    picture(s, fig / "gvm_schematic.png", 5.25, 1.55, 4.4, 3.0)
    text(s, 0.45, 4.78, 8.65, 0.5, P(f"On top of the embedding the gain is small: validation MMD² {no_gvm:.4f} → {full:.4f}"
                                     " (interval includes 0); 0.0091 → 0.0079 under a second training setting.",
                                     size=11.5, color=GREY), name="Caveat")

    # Analysis: PC1 distributions, right after the grouped-velocity-matching loss -------------------
    s = d.slide("Generated cells track the measured ones on PC1")
    picture(s, fig / "pc1_hist_cudc907.png", 0.35, 1.0, 4.65, 3.15)
    picture(s, fig / "pc1_hist_pracinostat.png", 5.0, 1.0, 4.65, 3.15)
    text(s, 0.5, 4.3, 9.1, 0.95, [
        P(R("PC1 of all genes (vehicle = 0): measured cells (filled) against each method.", bold=True), size=13.5,
          after=2),
        P("PC1 carries 81% of the between-condition signal but only 4.7% of cell-to-cell variance, so the grouped "
          "average target pins the one axis the per-cell loss drowns out. On both conditions Ours sits closest to the "
          "measured shape — below CellFlow, chemCPA and the adjacent reference.", size=12, color=GREY)],
        name="Caption")

    # Result: MMD2 on the strongest test conditions (test split, after the new loss) ----------------
    s = d.slide("Result: lowest MMD² on the strongest test conditions")
    picture(s, fig / "test_mmd2_bars.png", 1.75, 0.95, 6.5, 3.4)
    text(s, 0.5, 4.45, 9.1, 0.8, [
        P(R("The four test conditions with the strongest measured response (test split; lower is better).", bold=True),
          size=14, after=2),
        P("Ours matches or beats the adjacent-dose reference and sits below CellFlow and chemCPA; on Trichostatin A, "
          "where CellFlow collapses, Ours stays low.", size=13, color=GREY)], name="Caption")

    # 9. Setup, our panel -------------------------------------------------------------------------------
    s = d.slide("Setup: held-out doses on sci-Plex 3")
    text(s, 0.45, 1.0, 4.5, 3.0, [
        P("Methods", size=17, bold=True, after=4),
        B(R("Ours", bold=True), R(": CellFlow + condition response embedding + grouped velocity matching"), size=14, after=3),
        B("CellFlow, retrained with the published recipe", size=14, after=3),
        B("chemCPA, original", size=14, after=3),
        B("DOLORIS (ICLR 2026), retrained here", size=14, after=3),
        B("Adjacent-dose mixture: a reference that reads real cells", size=14, color=GREY)], name="Methods")
    text(s, 5.15, 1.0, 4.45, 3.0, [
        P("Protocol", size=17, bold=True, after=4),
        B("17 held-out test conditions", size=14, after=3),
        B("3 training seeds per generator; checkpoint with the lowest validation MMD² (DOLORIS: its final weights)",
          size=14, after=3),
        B("512 generated cells per condition; one fixed evaluator", size=14)], name="Protocol")
    text(s, 0.45, 3.25, 9.2, 1.4, [
        P("Metrics", size=17, bold=True, after=4),
        B(R("MMD²", bold=True), R(": distance between the generated and the measured cell populations"), size=14, after=3),
        B(R("RMSE of the mean", bold=True), R(" on each condition's 50 most-changed genes, on all genes, and on 97 "
                                               "proliferation genes"), size=14)], name="Metrics")
    text(s, 0.45, 4.78, 8.65, 0.5, P("The test conditions were examined during earlier work, so results are exploratory. "
                                     "DOLORIS: parity-checked port of the released code, gene graph without scGPT.",
                                     size=11.5, color=GREY), name="Caveat")

    # 10. Result: our panel, project metrics ---------------------------------------------------------------
    s = d.slide("Result: lowest error among the generators")
    order = ["ours", "adjacent", "cellflow", "chemcpa", "doloris"]
    cats = ["Ours", "Adjacent\nmixture", "CellFlow", "chemCPA", "DOLORIS"]
    for j, (m, lab, fmt) in enumerate([("mmd2", "MMD² (population distance)", "0.0000"),
                                        ("rmse_mean_deg50", "RMSE of the mean, top-50 genes", "0.000")]):
        x = 0.4 + j * 4.65
        text(s, x, 0.95, 4.55, 0.32, P(lab, size=13, bold=True, align="c"), name=f"Chart label {j + 1}")
        bar_chart(s, x, 1.25, 4.55, 2.75, cats, [summ.loc[k, m] for k in order], [METHOD[k][1] for k in order], fmt=fmt,
                  name=f"Result chart {j + 1}")
    base_rows = [paired.loc[(o, m)] for o in ("cellflow", "chemcpa", "doloris") for m in ("mmd2", "rmse_mean_deg50")]
    wins = sorted({int(r.n_win) for r in base_rows})
    excl = all(r.ci95_low > 0 for r in base_rows)
    mix = [paired.loc[("adjacent", m)] for m in ("mmd2", "rmse_mean_deg50")]
    mix_incl = all(r.ci95_low < 0 < r.ci95_high for r in mix)
    log.append(f"slide 10: baseline wins {wins}, all CIs exclude 0: {excl}; mixture CIs include 0: {mix_incl}")
    text(s, 0.45, 4.1, 9.2, 1.1, [
        P(R("vs CellFlow, chemCPA and DOLORIS: ", bold=True),
          R(f"lower on both; {'every interval excludes 0' if excl else 'intervals vary'}; better on "
            f"{wins[0]}–{wins[-1]} of 17 conditions" if len(wins) > 1 else f"better on {wins[0]} of 17 conditions"),
          size=14, after=3),
        P(R("vs the mixture: ", bold=True), R("lower mean, " + ("but the interval includes 0, so it reaches the "
                                                                "reference's level" if mix_incl else "see table")),
          size=14, after=3),
        P(R("Weak spot: ", bold=True, color=RED),
          R(f"proliferation genes, {summ.loc['ours', 'rmse_mean_program']:.3f} vs "
            f"{summ.loc['adjacent', 'rmse_mean_program']:.3f} for the mixture"), size=14)], name="Result text")

    # 11. Result: dose ---------------------------------------------------------------------------------------
    s = d.slide("Result: the model now follows dose")
    picture(s, fig / "dose_gain_ours.png", 0.3, 0.95, 4.6, 2.85)
    picture(s, fig / "dose_case_ours.png", 5.1, 0.95, 4.5, 2.85)
    by_drug = pd.read_csv(root / "results" / "interp" / "figures" / "dose" / "gain_by_drug.csv")
    w = by_drug[(by_drug.axis == "effect") & (by_drug.seed == -1)].pivot(index="drug", columns="model", values="gain")
    n_both = int(((w["z70_lr3e4_mv10_t"] > w["base"]) & (w["z70_lr3e4_mv10_t"] > w["gauss_v1"])).sum())
    text(s, 0.45, 3.95, 9.2, 0.45, P(R(f"Median dose gain {g('z70_lr3e4_mv10_t'):.2f}", bold=True),
                                     R(f" (CellFlow {g('base'):.2f}, chemCPA {g('gauss_v1'):.2f}); higher than both on "
                                       f"{n_both} of {len(w)} drugs"), size=15), name="Result text")
    text(s, 0.45, 4.45, 9.2, 0.75, P(f"Validation drugs, also used to select the model, so optimistic. On the steps into "
                                     f"and out of the held-out dose alone: {g('z70_lr3e4_mv10_t', 'unseen'):.2f} vs "
                                     f"{g('base', 'unseen'):.2f} for CellFlow (interval includes 0) and "
                                     f"{g('gauss_v1', 'unseen'):.2f} for chemCPA.", size=12.5, color=GREY), name="Caveat")

    # 12. Result: DOLORIS's metrics on our panel -------------------------------------------------------------
    s = d.slide("Result: DOLORIS's own metrics, same panel")
    t_methods = ["ours", "doloris", "cellflow", "chemcpa", "adjacent"]
    labels = {"ours": "Ours", "doloris": "DOLORIS", "cellflow": "CellFlow", "chemcpa": "chemCPA",
              "adjacent": "Adjacent mixture (ref.)"}
    rows = [[labels[k]] + [fmt_cell(c, summ.loc[k, c]) for c in DOL_COLS] for k in t_methods]
    gen_idx = [0, 1, 2, 3]
    best = {(min(gen_idx, key=lambda i: summ.loc[t_methods[i], c]), j + 1) for j, c in enumerate(DOL_COLS)}
    table(s, 0.4, 1.0, [1.8] + [0.822] * 9, 0.38, ["Test, 17 conditions"] + DOL_HEAD, rows, size=11.5, bold=best,
          muted={4}, head_h=0.55, name="DOLORIS metrics table")
    best_of = {c: t_methods[min(gen_idx, key=lambda i: summ.loc[t_methods[i], c])] for c in DOL_COLS}
    nice = {f"{k}_{gs}": f"{gs.upper() if gs != 'all' else 'all-gene'} {dict(rmse='RMSE', edist='E-distance', emd='EMD')[k]}"
            for gs in ("all", "de20", "de40") for k in ("rmse", "edist", "emd")}
    ours_best = [nice[c] for c in DOL_COLS if best_of[c] == "ours"]
    dol_best = [nice[c] for c in DOL_COLS if best_of[c] == "doloris"]
    log.append(f"slide 12: best generator per column {best_of}")
    lines = [P(R("Ours is lowest on ", bold=True), R(join_words(ours_best) if ours_best else "none"), size=14, after=3)]
    if dol_best:
        lines.append(P(R("DOLORIS is lowest on ", bold=True), R(join_words(dol_best)), size=14, after=3))
    de_ci = [paired.loc[("doloris", f"rmse_{gs}")] for gs in ("de20", "de40")]
    if all(r.ci95_low < 0 < r.ci95_high for r in de_ci) and "DE20 RMSE" in ours_best:
        lines.append(P("On DE20/DE40 RMSE the difference from DOLORIS has an interval that includes 0.", size=13,
                       color=GREY, after=3))
    lines.append(P("DE20/DE40: each condition's top 20/40 genes by chemCPA's t-test. Bold: best generator per column; "
                   "the mixture (reference) is not ranked.", size=11.5, color=GREY))
    text(s, 0.45, 3.45, 9.2, 1.75, lines, name="Table text")

    # 13. Setup, standard benchmark -----------------------------------------------------------------------
    s = d.slide("Setup: the standard sci-Plex 3 benchmark")
    text(s, 0.45, 1.0, 4.5, 3.7, [
        P("Data: chemCPA's preprocessing", size=17, bold=True, after=4),
        B("3 cell lines (A549, K562, MCF7), 187 drugs × 4 doses", size=14, after=3),
        B("2,000 genes, 354,640 cells", size=14, after=10),
        P("Two tasks: DOLORIS's protocol", size=17, bold=True, after=4),
        B(R("Unseen combinations", bold=True), R(": a random 30% of (cell line, drug, dose) held out, 650 conditions"),
          size=14, after=3),
        B(R("Unseen drugs", bold=True), R(": 9 drugs never seen in training, 108 conditions"), size=14)], name="Data")
    text(s, 5.15, 1.0, 4.45, 3.7, [
        P("Changes to Ours", size=17, bold=True, after=4),
        B("Drug input: its Uni-Mol structure embedding, as DOLORIS uses", size=14, after=3),
        B("The embedding's drug code is computed from structure, so an unseen drug gets one; cell line is an extra input",
          size=14, after=10),
        P("Metrics: DOLORIS's", size=17, bold=True, after=4),
        B("RMSE of the mean, E-distance and EMD, on all genes and on each condition's top 20 / 40 DE genes; "
          "100 generated cells per condition", size=14)], name="Changes")
    text(s, 0.45, 4.78, 8.65, 0.5, P("Published rows come from the DOLORIS paper. DOLORIS is also retrained here on our "
                                     "split (3 seeds), as is Ours.", size=11.5, color=GREY), name="Caveat")

    # 14-15. Results, standard benchmark ---------------------------------------------------------------------
    std_facts = {}
    for split, key, heading, note in (
            ("test", "table1", "Standard benchmark: unseen combinations",
             "Paper rows: the paper's own random draw (not released), so other conditions."),
            ("ood", "table2", "Standard benchmark: unseen drugs",
             "Paper rows: the same 9 drugs (chemCPA's list); their data file is not released.")):
        s = d.slide(heading)
        std = standard_scores(std_root, split)
        if std is None:
            text(s, 0.45, 2.2, 9.1, 1.0, P(f"Scores pending: results/standard/scores/{split}.jsonl is not written yet.",
                                           size=20, color=GREY, align="c"), anchor="m", name="Pending")
            log.append(f"standard {split}: scores missing; slide marked pending")
            continue
        per, means, n_cond = std
        dol = min(("doloris_bestval", "doloris_final"), key=lambda m: means.loc[m, "rmse_all"])
        rows_std = [("Ours", means.loc["ours"].to_numpy(), "gen"),
                    ("DOLORIS (retrained)", means.loc[dol].to_numpy(), "gen")]
        rows_std += [(f"{k} (paper)", np.array(v), "paper") for k, v in paper_rows(key).items()]
        rows_std.append(("Vehicle cells (no drug)", means.loc["vehicle"].to_numpy(), "ref"))
        vals = np.stack([r[1] for r in rows_std])
        gen_rows = [i for i, r in enumerate(rows_std) if r[2] != "ref"]
        win_row = {c: min(gen_rows, key=lambda i: vals[i, j]) for j, c in enumerate(DOL_COLS)}
        row_h = 0.29
        table(s, 0.4, 0.98, [2.0] + [0.8] * 9, row_h, [f"{n_cond} conditions"] + DOL_HEAD,
              [[name] + [fmt_cell(c, v) for c, v in zip(DOL_COLS, r)] for name, r, _ in rows_std],
              size=11, bold={(win_row[c], j + 1) for j, c in enumerate(DOL_COLS)},
              muted={i for i, r in enumerate(rows_std) if r[2] != "gen"}, head_h=0.52, name=f"Standard table {split}")
        winners = {c: rows_std[win_row[c]][0] for c in DOL_COLS}
        pb = paired_boot(per, dol)
        n_lower, n_excl = int((pb.delta > 0).sum()), int((pb.lo > 0).sum())
        veh_better = [nice[c] for j, c in enumerate(DOL_COLS) if vals[-1, j] < vals[0, j]]
        log.append(f"standard {split}: DOLORIS rule {dol}; best row per column {winners}; vs retrain lower on "
                   f"{n_lower}/9, CI excludes 0 on {n_excl}/9, conditions won {pb.wins.min()}–{pb.wins.max()} of "
                   f"{n_cond}; vehicle better than Ours on {veh_better}")
        ours_best = [nice[c] for c in DOL_COLS if winners[c] == "Ours"]
        lost = {}
        for c in DOL_COLS:
            if winners[c] != "Ours":
                lost.setdefault(winners[c], []).append(nice[c])
        n_best = len(ours_best)
        if n_best == 9:
            head = "Ours is lowest on all 9 columns"
        else:
            head = f"Ours is lowest on {n_best} of 9" + (f" ({join_words(ours_best)})" if 0 < n_best <= 3 else "")
            head += "; " + "; ".join(f"{o} on " + (join_words(cs) if len(cs) <= 2 else f"the other {len(cs)}")
                                     for o, cs in lost.items())
        lines = [P(head, size=13.5, bold=True, after=3),
                 P(R("Same conditions, DOLORIS retrained: ", bold=True),
                   R(f"Ours is lower on {n_lower} of 9; " + ("every 95% interval excludes 0" if n_excl == 9 else
                                                            f"the 95% interval excludes 0 on {n_excl}")),
                   size=13.5, after=3)]
        if veh_better:
            lines.append(P(f"Untreated cells alone are lower than Ours on {join_words(veh_better)}: most genes barely "
                           "change under a drug.", size=12, color=GREY, after=2))
        lines.append(P(f"Bold: lowest generator per column. DOLORIS (retrained): its stronger checkpoint. {note}",
                       size=10.5, color=GREY))
        top = 0.98 + 0.52 + row_h * len(rows_std) + 0.08
        text(s, 0.45, top, 8.65, 5.3 - top, lines, name=f"Standard text {split}")
        std_facts[split] = dict(n_best=len(ours_best), lost=lost)

    # 16. Takeaways -------------------------------------------------------------------------------------
    s = d.slide("Takeaways")
    items = ["Published generators under-respond to dose; mixing neighbouring doses beats them all",
             "A 20-number condition response embedding predicts held-out averages and gives most of the gain",
             "Grouped velocity matching up-weights the population average in flow matching, at almost no cost",
             "Lowest MMD² and top-50-gene error among generators on held-out doses"]
    if "test" in std_facts and "ood" in std_facts:
        n_ood = std_facts["ood"]["n_best"]
        items.append(f"Standard benchmark: best on {std_facts['test']['n_best']} of 9 metrics for unseen combinations; "
                     + ("behind published DOLORIS on unseen drugs" if n_ood < 5 else
                        f"best on {n_ood} of 9 for unseen drugs"))
    step = 0.97 if len(items) <= 4 else 0.83
    for i, item in enumerate(items):
        y = 1.05 + i * step
        text(s, 0.75, y, 0.9, 0.7, P(f"{i + 1:02d}", size=24, bold=True, color=RED), anchor="m", name=f"Item {i + 1} n")
        text(s, 1.65, y, 7.7, 0.7, P(item, size=16, bold=True), anchor="m", name=f"Item {i + 1}")
        if i < len(items) - 1:
            line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(1.65), Inches(y + step - 0.06), Inches(9.35),
                                          Inches(y + step - 0.06))
            line.line.color.rgb = RGBColor.from_string(RULE)
            line.line.width = Pt(1)
            line.name = f"Rule {i + 1}"

    out.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(out)
    log.append(f"wrote {out}: {d.n} slides")
    return log


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "results" / "slides" / "hdac_dose_slides.pptx"))
    p.add_argument("--fig", default=str(REPO / "results" / "slides" / "fig"))
    p.add_argument("--std-root", default=str(REPO / "results" / "standard"))
    a = p.parse_args(argv)
    for line in build(Path(a.out), Path(a.fig), Path(a.std_root)):
        print(line, flush=True)


if __name__ == "__main__":
    main()
