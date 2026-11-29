"""Layout preview of a .pptx without an office suite: draw every slide from its shape geometry, with
Liberation Sans (Arial's metrics), and report layout faults.

It is a check of layout, not a faithful render: text is wrapped and measured the way PowerPoint does for
Arial (word wrap, single line spacing ~1.17 em), pictures are pasted, tables are drawn as grids that grow
to fit, and native charts are sketched (bars, labels, legend) rather than rendered by a chart engine.

Faults reported (also written to <out>/faults.txt):
  overflow   text taller than its box (or a table cell growing its row)
  long word  a word wider than its box
  overlap    text, a picture, a chart or a table overlapping another one (containers excluded)
  off-slide  a shape extending past the slide edge

usage: python -m sciplex_slides.preview results/slides/hdac_dose_slides.pptx --out results/slides/preview
"""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn

from .style import font_path

DPI = 144
EMU = 914400
LINE = 1.17  # single line spacing for Arial, in em
_fonts: dict = {}


def font(size_px: float, bold: bool, italic: bool):
    key = (round(size_px * 4) / 4, bool(bold), bool(italic))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(str(font_path(bold, italic)), max(1, int(round(key[0]))))
    return _fonts[key]


def px(emu) -> float:
    return float(emu) / EMU * DPI


def rgb(hexs: str | None, default=(0, 0, 0)):
    if not hexs:
        return default
    h = str(hexs)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def run_style(run, default_pt=18.0):
    f = run.font
    size = f.size.pt if f.size is not None else default_pt
    try:
        color = str(f.color.rgb) if f.color and f.color.type is not None else None
    except AttributeError:
        color = None
    base = run._r.find(qn("a:rPr"))
    shift = int(base.get("baseline", "0")) if base is not None else 0
    return dict(size=size, bold=bool(f.bold), italic=bool(f.italic), color=color, shift=shift)


def paragraph_items(p):
    """Runs and slide-number fields of a paragraph as (text, style)."""
    items = []
    for child in p._p:
        tag = etree_tag(child)
        if tag == "r":
            from pptx.text.text import _Run
            r = _Run(child, p)
            items.append((r.text, run_style(r)))
        elif tag == "fld":
            rpr = child.find(qn("a:rPr"))
            size = int(rpr.get("sz", "1800")) / 100 if rpr is not None else 18
            t = child.find(qn("a:t"))
            items.append((t.text if t is not None else "", dict(size=size, bold=False, italic=False, color=None, shift=0)))
    return items


def etree_tag(el) -> str:
    return el.tag.split("}")[-1] if isinstance(el.tag, str) else ""


def layout(tf_paragraphs, width: float):
    """Wrap paragraphs into lines. Returns (lines, height, long_words); a line is dict(x0, w, h, tokens, align)."""
    lines, total, long_words = [], 0.0, []
    for p in tf_paragraphs:
        pPr = p._p.find(qn("a:pPr"))
        marL = px(int(pPr.get("marL", "0"))) if pPr is not None else 0.0
        indent = px(int(pPr.get("indent", "0"))) if pPr is not None else 0.0
        bullet = pPr is not None and pPr.find(qn("a:buChar")) is not None
        before = p.space_before.pt * DPI / 72 if p.space_before is not None else 0.0
        after = p.space_after.pt * DPI / 72 if p.space_after is not None else 0.0
        align = p.alignment or PP_ALIGN.LEFT
        items = paragraph_items(p)
        sizes = [st["size"] for _, st in items] or [18.0]
        em = max(sizes) * DPI / 72
        tokens = []
        for text, st in items:
            for part in re.findall(r"\S+\s*|\s+", text):
                f = font(st["size"] * DPI / 72 * (0.7 if st["shift"] else 1), st["bold"], st["italic"])
                tokens.append((part, f, st))
        total += before
        avail = width - marL
        cur, cur_w = [], 0.0
        par_lines = []
        for tok in tokens:
            tw = tok[1].getlength(tok[0])
            if cur and cur_w + tok[1].getlength(tok[0].rstrip()) > avail:
                par_lines.append(cur)
                cur, cur_w = [], 0.0
                if not tok[0].strip():
                    continue
            if tok[1].getlength(tok[0].rstrip()) > avail:
                long_words.append(tok[0].strip())
            cur.append(tok)
            cur_w += tw
        par_lines.append(cur)
        for i, ln in enumerate(par_lines):
            w = sum(t[1].getlength(t[0]) for t in ln) - (ln[-1][1].getlength(ln[-1][0]) - ln[-1][1].getlength(ln[-1][0].rstrip())
                                                         if ln else 0)
            lines.append(dict(x0=marL, w=w, h=em * LINE, tokens=ln, align=align, y=total,
                              bullet=(bullet and i == 0), bx=marL + indent, em=em))
            total += em * LINE
        total += after
    return lines, total, long_words


def draw_lines(draw, lines, x, y, w, offset_y):
    for ln in lines:
        if ln["align"] == PP_ALIGN.CENTER:
            lx = x + ln["x0"] + (w - ln["x0"] - ln["w"]) / 2
        elif ln["align"] == PP_ALIGN.RIGHT:
            lx = x + w - ln["w"]
        else:
            lx = x + ln["x0"]
        ly = y + offset_y + ln["y"]
        if ln["bullet"] and ln["tokens"]:
            st = ln["tokens"][0][2]
            draw.text((x + ln["bx"], ly), "•", font=font(st["size"] * DPI / 72, False, False), fill=rgb(st["color"]))
        for text, f, st in ln["tokens"]:
            dy = (-0.1 if st["shift"] > 0 else 0.25 if st["shift"] < 0 else 0) * ln["em"]
            draw.text((lx, ly + dy), text, font=f, fill=rgb(st["color"]))
            lx += f.getlength(text)


def text_frame(draw, tf, x, y, w, h, name, faults, slide_no, check=True):
    """Lay out and draw a text frame inside (x, y, w, h); return the ink rect or None."""
    ml, mr = px(tf.margin_left), px(tf.margin_right)
    mt, mb = px(tf.margin_top), px(tf.margin_bottom)
    iw, ih = w - ml - mr, h - mt - mb
    lines, total, long_words = layout(tf.paragraphs, iw)
    if not any(ln["tokens"] for ln in lines):
        return None
    anchor = tf.vertical_anchor
    off = (ih - total) / 2 if anchor == MSO_ANCHOR.MIDDLE else (ih - total) if anchor == MSO_ANCHOR.BOTTOM else 0
    draw_lines(draw, lines, x + ml, y + mt, iw, off)
    if check and total > ih + 0.03 * DPI:
        faults.append(f"slide {slide_no}: overflow in '{name}' by {(total - ih) / DPI:.2f} in")
    for wd in long_words:
        faults.append(f"slide {slide_no}: long word '{wd}' in '{name}'")
    used = [ln for ln in lines if ln["tokens"]]
    top = y + mt + off + min(ln["y"] for ln in used)
    bottom = y + mt + off + max(ln["y"] + ln["h"] for ln in used)
    left = x + ml + min(ln["x0"] if ln["align"] == PP_ALIGN.LEFT else (iw - ln["w"]) / 2 if ln["align"] == PP_ALIGN.CENTER
                        else iw - ln["w"] for ln in used)
    right = x + ml + max((ln["x0"] + ln["w"]) if ln["align"] == PP_ALIGN.LEFT else (iw + ln["w"]) / 2
                         if ln["align"] == PP_ALIGN.CENTER else iw for ln in used)
    return (left, top, right, bottom)


def num_text(v: float, fmt: str) -> str:
    m = re.match(r'0(?:\.(0+))?(?:"(.*)")?$', fmt or "0")
    dec = len(m.group(1)) if m and m.group(1) else 0
    suffix = m.group(2) if m and m.group(2) else ""
    return f"{v:.{dec}f}{suffix}"


def draw_chart(draw, chart, x, y, w, h):
    plot = chart.plots[0]
    cats = [str(c) for c in plot.categories]
    series = [(s.name, list(s.values), s) for s in plot.series]
    f = font(11 * DPI / 72, False, False)
    top = y + (0.32 * DPI if chart.has_legend else 0.1 * DPI)
    n_lines = max(c.count("\n") + 1 for c in cats)
    bottom = y + h - (n_lines * 11 * LINE / 72 * DPI + 0.1 * DPI)
    va = chart.value_axis
    vmax = va.maximum_scale or max(max(v) for _, v, _ in series) * 1.15
    axis_w = 0.35 * DPI if va.visible else 0.05 * DPI
    left, right = x + axis_w, x + w - 0.05 * DPI
    if va.visible and va.has_major_gridlines and va.major_unit:
        t = 0.0
        while t <= vmax + 1e-9:
            gy = bottom - (bottom - top) * t / vmax
            draw.line([(left, gy), (right, gy)], fill=(217, 217, 217), width=1)
            draw.text((x, gy - 8), num_text(t, va.tick_labels.number_format), font=f, fill=(0, 0, 0))
            t += va.major_unit
    draw.line([(left, bottom), (right, bottom)], fill=(191, 191, 191), width=1)
    slot = (right - left) / len(cats)
    gap = plot.gap_width / 100
    bar_w = slot / (len(series) + gap)
    dl = plot.data_labels if plot.has_data_labels else None
    for i, cat in enumerate(cats):
        x0 = left + i * slot + bar_w * gap / 2
        for k, (_, vals, s) in enumerate(series):
            v = vals[i]
            try:
                c = s.points[i].format.fill.fore_color.rgb
            except Exception:
                c = None
            try:
                c = c or s.format.fill.fore_color.rgb
            except Exception:
                c = c or "808080"
            bx0 = x0 + k * bar_w
            by0 = bottom - (bottom - top) * v / vmax
            draw.rectangle([bx0, by0, bx0 + bar_w * 0.98, bottom], fill=rgb(str(c)))
            if dl is not None:
                lab = num_text(v, dl.number_format)
                lf = font((dl.font.size.pt if dl.font.size else 11) * DPI / 72, False, False)
                draw.text((bx0 + bar_w / 2 - lf.getlength(lab) / 2, by0 - lf.size * 1.25), lab, font=lf, fill=(0, 0, 0))
        for j, part in enumerate(cat.split("\n")):
            draw.text((left + i * slot + slot / 2 - f.getlength(part) / 2, bottom + 4 + j * f.size * LINE), part, font=f,
                      fill=(0, 0, 0))
    if chart.has_legend:
        lx = x + w / 2 - sum(f.getlength(n) + 30 for n, _, _ in series) / 2
        for n, _, s in series:
            try:
                c = s.format.fill.fore_color.rgb
            except Exception:
                c = "808080"
            draw.rectangle([lx, y + 6, lx + 12, y + 18], fill=rgb(str(c)))
            draw.text((lx + 16, y + 3), n, font=f, fill=(0, 0, 0))
            lx += f.getlength(n) + 30


def draw_table(draw, tbl, x, y, faults, slide_no, name):
    widths = [px(c.width) for c in tbl.columns]
    yy = y
    for i, row in enumerate(tbl.rows):
        rh = px(row.height)
        need = 0.0
        for j, cell in enumerate(row.cells):
            tf = cell.text_frame
            iw = widths[j] - px(cell.margin_left) - px(cell.margin_right)
            _, tot, _ = layout(tf.paragraphs, iw)
            need = max(need, tot + px(cell.margin_top) + px(cell.margin_bottom))
        if need > rh + 1:
            faults.append(f"slide {slide_no}: table '{name}' row {i} grows by {(need - rh) / DPI:.2f} in")
            rh = need
        xx = x
        for j, cell in enumerate(row.cells):
            try:
                fill = rgb(str(cell.fill.fore_color.rgb), (255, 255, 255))
            except Exception:
                fill = (255, 255, 255)
            draw.rectangle([xx, yy, xx + widths[j], yy + rh], fill=fill, outline=(0, 0, 0), width=1)
            ml, mt = px(cell.margin_left), px(cell.margin_top)
            iw = widths[j] - ml - px(cell.margin_right)
            lines, tot, _ = layout(cell.text_frame.paragraphs, iw)
            draw_lines(draw, lines, xx + ml, yy + mt, iw, (rh - mt - px(cell.margin_bottom) - tot) / 2)
            xx += widths[j]
        yy += rh
    return (x, y, x + sum(widths), yy)


def overlap(a, b, tol=0.03 * DPI) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol


def render(path: Path, out: Path) -> list[str]:
    prs = Presentation(str(path))
    W, H = px(prs.slide_width), px(prs.slide_height)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("slide-*.png"):
        old.unlink()
    faults: list[str] = []
    images = []
    for n, slide in enumerate(prs.slides, start=1):
        img = Image.new("RGB", (int(round(W)), int(round(H))), "white")
        draw = ImageDraw.Draw(img)
        ink = []  # (rect, name, is_container)
        for sh in slide.shapes:
            x, y, w, h = px(sh.left or 0), px(sh.top or 0), px(sh.width or 0), px(sh.height or 0)
            if sh.shape_type != MSO_SHAPE_TYPE.LINE and (x < -1 or y < -1 or x + w > W + 1 or y + h > H + 1):
                faults.append(f"slide {n}: '{sh.name}' extends past the slide edge")
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((max(1, int(w)), max(1, int(h))))
                img.paste(pic, (int(x), int(y)))
                ink.append(((x, y, x + w, y + h), sh.name, False))
            elif getattr(sh, "has_chart", False) and sh.has_chart:
                draw_chart(draw, sh.chart, x, y, w, h)
                ink.append(((x, y, x + w, y + h), sh.name, False))
            elif getattr(sh, "has_table", False) and sh.has_table:
                ink.append((draw_table(draw, sh.table, x, y, faults, n, sh.name), sh.name, False))
            elif sh.shape_type == MSO_SHAPE_TYPE.LINE:
                bx, by_, ex, ey = px(sh.begin_x), px(sh.begin_y), px(sh.end_x), px(sh.end_y)
                c = rgb(str(sh.line.color.rgb)) if sh.line.color and sh.line.color.type is not None else (127, 127, 127)
                wd = max(1, int(round((sh.line.width.pt if sh.line.width else 1) * DPI / 72)))
                draw.line([(bx, by_), (ex, ey)], fill=c, width=wd)
                if sh._element.find(".//" + qn("a:tailEnd")) is not None:
                    import math
                    ang = math.atan2(ey - by_, ex - bx)
                    s = 4 + 2.2 * wd
                    pts = [(ex, ey), (ex - s * math.cos(ang - 0.45), ey - s * math.sin(ang - 0.45)),
                           (ex - s * math.cos(ang + 0.45), ey - s * math.sin(ang + 0.45))]
                    draw.polygon(pts, fill=c)
            else:
                container = False
                if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                    container = True
                    try:
                        fill = rgb(str(sh.fill.fore_color.rgb)) if sh.fill.type == 1 else None
                    except Exception:
                        fill = None
                    try:
                        line = rgb(str(sh.line.color.rgb)) if sh.line.fill.type == 1 else None
                    except Exception:
                        line = None
                    lw = max(1, int(round((sh.line.width.pt if sh.line.width else 1) * DPI / 72)))
                    kind = sh.auto_shape_type
                    if kind == MSO_SHAPE.OVAL:
                        draw.ellipse([x, y, x + w, y + h], fill=fill, outline=line, width=lw)
                    elif kind == MSO_SHAPE.ROUNDED_RECTANGLE:
                        r = sh.adjustments[0] * min(w, h) if len(sh.adjustments) else 0.1 * min(w, h)
                        draw.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=fill, outline=line, width=lw)
                    else:
                        draw.rectangle([x, y, x + w, y + h], fill=fill, outline=line, width=lw)
                if sh.has_text_frame:
                    r = text_frame(draw, sh.text_frame, x, y, w, h, sh.name, faults, n)
                    if r and not container:
                        ink.append((r, sh.name, False))
                    if container:
                        ink.append(((x, y, x + w, y + h), sh.name, True))
        for i in range(len(ink)):
            for j in range(i + 1, len(ink)):
                (a, na, ca), (b, nb, cb) = ink[i], ink[j]
                if ca or cb:
                    continue
                if overlap(a, b):
                    faults.append(f"slide {n}: '{na}' overlaps '{nb}'")
        p = out / f"slide-{n:02d}.png"
        img.save(p)
        images.append(img)
    # contact sheet, 3 per row
    cols, tw = 3, 480
    th = int(tw * H / W)
    sheet = Image.new("RGB", (cols * (tw + 10) + 10, ((len(images) + cols - 1) // cols) * (th + 10) + 10), (200, 200, 200))
    for i, im in enumerate(images):
        sheet.paste(im.resize((tw, th)), (10 + (i % cols) * (tw + 10), 10 + (i // cols) * (th + 10)))
    sheet.save(out / "contact_sheet.png")
    (out / "faults.txt").write_text("\n".join(faults) + ("\n" if faults else ""))
    return faults


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pptx")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    faults = render(Path(a.pptx), Path(a.out))
    print(f"preview: {len(faults)} layout faults" + (":" if faults else ""))
    for f in faults:
        print("  " + f)


if __name__ == "__main__":
    main()
