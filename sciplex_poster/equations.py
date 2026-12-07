"""Annotated method equations for the poster, in Computer Modern (matplotlib mathtext, no LaTeX needed).

Style follows annotated-equation practice (annotate-equations, Keenan Crane): key terms coloured, a bracket
under each with a short plain-words label, no box. Carnegie Red marks our additions.

  m3_eq_embedding   A. condition response embedding: training fit and inference (unseen dose / unseen drug)
  m4_eq_grouped     B. grouped velocity matching: training loss

usage: python -m sciplex_poster.equations [--out results/poster/fig]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .style import OURS, REPO, setup_mpl

INK, NOTE, TAG, FRAME = "#000000", "#4A4A4A", "#4A4A4A", "#9A9A9A"
EQ_SIZE, NOTE_SIZE, TAG_SIZE = 34, 19, 25
DPI = 300


class Line:
    """Lay out math segments left to right in pixel units; annotated segments get a bracket and a label."""

    def __init__(self, fig, renderer, x0: float, y: float, note_size: float = NOTE_SIZE):
        self.fig, self.r, self.x, self.y, self.note_size = fig, renderer, x0, y, note_size
        self.lowest, self.top, self.end, self.right = y, y, x0, x0

    def seg(self, tex: str, color: str = INK, note: str | None = None, gap: float = 10, tier: int = 0):
        """tier 1 drops the label below the tier-0 labels (taller bracket stems), for crowded terms."""
        W, H = self.fig.bbox.width, self.fig.bbox.height
        t = self.fig.text(self.x / W, self.y / H, tex, fontsize=EQ_SIZE, color=color, va="baseline", ha="left")
        bb = t.get_window_extent(self.r)
        self.top, self.end = max(self.top, bb.y1), bb.x1
        self.right = max(self.right, bb.x1)
        if note:
            yb = bb.y0 - 14
            xc = (bb.x0 + bb.x1) / 2
            segs = [([bb.x0 + 4, bb.x0 + 4, bb.x1 - 4, bb.x1 - 4], [yb + 10, yb, yb, yb + 10])]
            if tier:  # thin leader from the bracket down to a label set below the tier-0 labels
                segs.append(([xc, xc], [yb, yb - 72 * tier + 6]))
                yb -= 72 * tier
            for xs, ys in segs:
                self.fig.add_artist(__import__("matplotlib").lines.Line2D(
                    [v / W for v in xs], [v / H for v in ys], color=color, lw=1.6 if len(xs) > 2 else 1.0))
            n = self.fig.text((bb.x0 + bb.x1) / 2 / W, (yb - 8) / H, note, fontsize=self.note_size, color=color,
                              ha="center", va="top", family="Liberation Sans", linespacing=1.1)
            nb = n.get_window_extent(self.r)
            self.lowest, self.right = min(self.lowest, nb.y0), max(self.right, nb.x1)
        self.x = bb.x1 + gap
        return self


def box(fig, x0, y0, x1, y1, label, color):
    """Thin grey frame in pixel units with its label set into the top edge (white behind the text)."""
    from matplotlib.patches import Rectangle
    W, H = fig.bbox.width, fig.bbox.height
    fig.add_artist(Rectangle((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H, transform=fig.transFigure,
                             fill=False, edgecolor=FRAME, lw=1.4))
    fig.text((x0 + 22) / W, y1 / H, label, fontsize=TAG_SIZE, color=color, style="italic", family="Liberation Sans",
             ha="left", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=4))


def arrow(fig, xa, ya, xb, yb):
    from matplotlib.patches import FancyArrowPatch
    W, H = fig.bbox.width, fig.bbox.height
    fig.add_artist(FancyArrowPatch((xa / W, ya / H), (xb / W, yb / H), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=22, lw=1.6, color=INK, shrinkA=0, shrinkB=0))


def tag(fig, renderer, x, y, s):
    """Row label in the equations' own face (Computer Modern italic, sentence case), like a paper's run-in label."""
    W, H = fig.bbox.width, fig.bbox.height
    fig.text(x / W, y / H, r"$\mathit{" + s + "}$", fontsize=TAG_SIZE, color=TAG, va="baseline", ha="left")


def draw(out: Path) -> None:
    plt = setup_mpl()
    plt.rcParams.update({"mathtext.fontset": "cm"})
    C = OURS
    TAGW = 150  # px of left gutter for the Training / Inference labels

    # A: condition response embedding -------------------------------------------------------------
    # Two framed blocks (seen drug: training + inference; unseen drug: inference), each z_c arrowing into
    # one shared v_theta on the right.
    fig = plt.figure(figsize=(15.0, 9.4), dpi=100)
    r = fig.canvas.get_renderer()
    H = fig.bbox.height
    BX, PAD = 10, 30            # frame left edge; inner padding
    W_A = fig.bbox.width
    TX = BX + 28                # row labels inside the frame
    EX = TX + TAGW              # equations start
    y = H - 85
    tag(fig, r, TX, y, "Training")
    train = (Line(fig, r, EX, y)
             .seg(r"$\min_{\varphi,\,e}\ \sum_{c}\ \Vert$", gap=14)
             .seg(r"$f_\varphi($", C, gap=2)
             .seg(r"$e_d$", C, "drug code", gap=2)
             .seg(r"$,\ $", C, gap=2)
             .seg(r"$\log s$", C, "dose", gap=2)
             .seg(r"$)$", C, gap=18)
             .seg(r"$-$", gap=18)
             .seg(r"$V$", INK, "top-$k$ right singular vectors of $\\Delta$ ($\\Delta$: matrices at the right)", gap=4, tier=1)
             .seg(r"$($", gap=2)
             .seg(r"$\mu_c$", INK, "treated\nmean", gap=12)
             .seg(r"$-$", gap=12)
             .seg(r"$\mu_0$", INK, "control\nmean", gap=4)
             .seg(r"$)$", gap=8)
             .seg(r"$\Vert^2$"))
    y -= 210
    tag(fig, r, TX, y, "Inference")
    seen = (Line(fig, r, EX, y)
            .seg(r"$z_c = f_\varphi($", C, gap=2)
            .seg(r"$e_d$", C, "seen drug", gap=2)
            .seg(r"$,\ \ \ $", C, gap=2)
            .seg(r"$\log s^{*}$", C, "held-out dose", gap=2)
            .seg(r"$)$", C))
    x1 = max(train.right, seen.right) + PAD
    seen_bot = min(train.lowest, seen.lowest) - 22
    y = seen_bot - 135
    tag(fig, r, TX, y, "Inference")
    # report Eq. combine: z = g (beta z_sim + (1 - beta) z_ridge); z_sim, z_ridge spelled out on the next row
    unseen = (Line(fig, r, EX, y)
              .seg(r"$z_c =$", C, gap=12)
              .seg(r"$g$", C, gap=6)
              .seg(r"$(\,$", C, gap=2)
              .seg(r"$\beta$", C, gap=6)
              .seg(r"$z^{\mathrm{sim}}$", C, "similarity-\nweighted average", gap=14)
              .seg(r"$+\ (1-\beta)$", C, gap=8)
              .seg(r"$z^{\mathrm{ridge}}$", C, "ridge regression\non the descriptor", gap=4)
              .seg(r"$\,)$", C))
    y = unseen.lowest - 75
    parts = (Line(fig, r, EX, y)
             .seg(r"$z^{\mathrm{sim}} = \sum_{d'}$", C, gap=12)
             .seg(r"$w_{d'}$", C, "similarity\nweight", gap=80)
             .seg(r"$\tilde{y}_{d',\,s}$", C, "measured shift of\n$d'$ at dose $s$", gap=70)
             .seg(r"$z^{\mathrm{ridge}} = W_s$", C, gap=4)
             .seg(r"$\phi(d)$", C, "drug\ndescriptor", gap=6)
             .seg(r"$+\ b_s$", C))
    hint = fig.text(EX / W_A, (parts.lowest - 16) / H,
                    r"$w_{d'}$ is larger the more seen drug $d'$ resembles the new drug;  $\beta$: weight,  $g$: gain"
                    "\n" r"$\phi,\ \tau,\ \beta,\ g$: chosen by leave-one-drug-out on the training drugs,"
                    "\nwhich also gives the embeddings of training conditions",
                    fontsize=NOTE_SIZE, color=C, family="Liberation Sans", ha="left", va="top", linespacing=1.3)
    x1 = max(x1, unseen.right + PAD, parts.right + PAD, hint.get_window_extent(r).x1 + PAD)
    unseen_bot = hint.get_window_extent(r).y0 - 18
    box(fig, BX, unseen_bot, x1, unseen.top + 30, "Unseen drug", C)
    box(fig, BX, seen_bot, x1, train.top + 26, "Seen drug", C)
    # both embeddings feed the same flow: short elbow connectors join into one arrow
    from matplotlib.lines import Line2D
    W = fig.bbox.width
    ys, yu = seen.y + 12, unseen.y + 12
    xj, vy = x1 + 28, (ys + yu) / 2
    for xs_, ys_ in (([x1, xj], [ys, ys]), ([x1, xj], [yu, yu]), ([xj, xj], [ys, yu])):
        fig.add_artist(Line2D([v / W for v in xs_], [v / H for v in ys_], color=INK, lw=1.6))
    arrow(fig, xj, vy, xj + 40, vy)
    flow = Line(fig, r, xj + 50, vy - 12).seg(r"$v_\theta(t,\ x,\ c,\ z_c)$", INK, "flow model")
    # where the free slot under v_theta lies, as fractions of the saved (tight-cropped) image, for preview.py
    import json
    tb, pad = fig.get_tightbbox(r), 0.05
    X0, Y1 = tb.x0 - pad, tb.y1 + pad
    Wi, Hi = tb.width + 2 * pad, tb.height + 2 * pad
    fx = lambda px: (px / fig.dpi - X0) / Wi
    fy = lambda py: (Y1 - py / fig.dpi) / Hi  # from the top
    (out / "m3_eq_embedding.json").write_text(json.dumps({
        "slot_left": fx(x1 + 14), "slot_top": fy(flow.lowest - 20), "slot_bottom": fy(unseen_bot)}, indent=1))
    fig.savefig(out / "m3_eq_embedding.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(out / "m3_eq_embedding.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out / 'm3_eq_embedding'}.{{png,pdf}}", flush=True)

    # B: grouped velocity matching ------------------------------------------------------------------
    fig = plt.figure(figsize=(11.0, 5.2), dpi=100)
    r = fig.canvas.get_renderer()
    H = fig.bbox.height
    y = H - 75
    tag(fig, r, 0, y, "Training")
    B_NOTE = 24  # B has room to spare on the poster: larger labels than in A
    (Line(fig, r, TAGW, y, B_NOTE)
     .seg(r"$L\ =$", gap=16)
     .seg(r"$\frac{1}{n}\sum_i \Vert r_i\Vert^2$", INK, "flow matching,\nper cell", gap=90)
     .seg(r"$+\ \lambda$", gap=10)
     .seg(r"$\Vert\frac{1}{n}\sum_i r_i\Vert^2$", C, "grouped: mean residual\nof condition $c$"))
    y -= 205
    (Line(fig, r, TAGW, y, B_NOTE)
     .seg(r"$r_i = v_\theta(t,\ x_t,\ c,\ z_c) - (x_1 - x_0)$", INK, "residual of cell $i$ at time $t$", gap=30)
     .seg(r"$x_t = (1-t)\,x_0 + t\,x_1$"))
    fig.savefig(out / "m4_eq_grouped.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(out / "m4_eq_grouped.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out / 'm4_eq_grouped'}.{{png,pdf}}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "results" / "poster" / "fig"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    draw(out)


if __name__ == "__main__":
    main()
