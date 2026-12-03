"""Annotated method equations for the poster, in Computer Modern (matplotlib mathtext, no LaTeX needed).

Style follows annotated-equation practice (annotate-equations, Keenan Crane): key terms coloured, a bracket
under each with a short plain-words label, no box. Carnegie Red marks our additions.

  m3_eq_embedding   A. condition response embedding: training fit and inference (unseen dose / unseen drug)
  m4_eq_grouped     B. grouped velocity matching: training loss and generation

usage: python -m sciplex_poster.equations [--out results/poster/fig]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .style import OURS, REPO, setup_mpl

INK, NOTE, TAG = "#000000", "#4A4A4A", "#4A4A4A"
EQ_SIZE, NOTE_SIZE, TAG_SIZE = 34, 19, 25
DPI = 300


class Line:
    """Lay out math segments left to right in pixel units; annotated segments get a bracket and a label."""

    def __init__(self, fig, renderer, x0: float, y: float):
        self.fig, self.r, self.x, self.y = fig, renderer, x0, y
        self.lowest = y

    def seg(self, tex: str, color: str = INK, note: str | None = None, gap: float = 10):
        W, H = self.fig.bbox.width, self.fig.bbox.height
        t = self.fig.text(self.x / W, self.y / H, tex, fontsize=EQ_SIZE, color=color, va="baseline", ha="left")
        bb = t.get_window_extent(self.r)
        if note:
            yb = bb.y0 - 14
            for xs, ys in (([bb.x0 + 4, bb.x0 + 4, bb.x1 - 4, bb.x1 - 4], [yb + 10, yb, yb, yb + 10]),):
                self.fig.add_artist(__import__("matplotlib").lines.Line2D(
                    [v / W for v in xs], [v / H for v in ys], color=color, lw=1.6))
            n = self.fig.text((bb.x0 + bb.x1) / 2 / W, (yb - 8) / H, note, fontsize=NOTE_SIZE, color=color,
                              ha="center", va="top", family="Liberation Sans", linespacing=1.1)
            self.lowest = min(self.lowest, n.get_window_extent(self.r).y0)
        self.x = bb.x1 + gap
        return self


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
    fig = plt.figure(figsize=(11.0, 5.6), dpi=100)
    r = fig.canvas.get_renderer()
    H = fig.bbox.height
    y = H - 75
    tag(fig, r, 0, y, "Training")
    (Line(fig, r, TAGW, y)
     .seg(r"$\min_{\varphi,\,e}\ \sum_{c}\ \Vert$", gap=14)
     .seg(r"$f_\varphi(e_d,\ \log s)$", C, "small network:\ndrug code + dose", gap=18)
     .seg(r"$-$", gap=18)
     .seg(r"$V(\mu_c-\mu_0)$", INK, "measured mean shift,\nin 20 directions", gap=8)
     .seg(r"$\Vert^2$"))
    y -= 180
    tag(fig, r, 0, y, "Inference")
    (Line(fig, r, TAGW, y)
     .seg(r"$z_c = f_\varphi(e_d,\ \log s^{*})$", C, "unseen dose: same network, new dose", gap=60)
     .seg(r"$\rightarrow\ \ v_\theta(t,\ x,\ c,\ $", gap=4)
     .seg(r"$z_c$", C, "input to\nthe flow", gap=4)
     .seg(r"$)$"))
    y -= 160
    (Line(fig, r, TAGW, y)
     .seg(r"$z_c =$", gap=14)
     .seg(r"$g_s\,\hat m_c$", C, "fitted size", gap=14)
     .seg(r"$\cdot\ \mathrm{unit}\left(\sum_{d'} w_{dd'}\,a_{d',s}\right)$", C,
          "unseen drug: direction from structurally similar training drugs"))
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
    (Line(fig, r, TAGW, y)
     .seg(r"$L\ =$", gap=16)
     .seg(r"$\frac{1}{n}\sum_i \Vert r_i\Vert^2$", INK, "flow matching,\nper cell", gap=20)
     .seg(r"$+\ \lambda$", gap=10)
     .seg(r"$\Vert\frac{1}{n}\sum_i r_i\Vert^2$", C, "grouped: average error\nof condition $c$", gap=30)
     .seg(r"$,\ \ \lambda = 10$"))
    y -= 195
    (Line(fig, r, TAGW, y)
     .seg(r"$r_i = v_\theta(t,\ x_t,\ c,\ z_c) - (x_1 - x_0)$", INK, "error of cell $i$ at time $t$", gap=30)
     .seg(r"$x_t = (1-t)\,x_0 + t\,x_1$"))
    y -= 165
    tag(fig, r, 0, y, "Inference")
    (Line(fig, r, TAGW, y)
     .seg(r"$\frac{dx}{dt} = v_\theta(t,\ x,\ c,\ z_c)$", INK, "integrate from $t=0$ to $1$", gap=40)
     .seg(r"$x(0)$", INK, "control cell", gap=14)
     .seg(r"$\rightarrow$", gap=14)
     .seg(r"$x(1)$", C, "generated cell"))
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
