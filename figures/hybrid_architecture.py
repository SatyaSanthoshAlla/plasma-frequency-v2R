"""Architecture schematic of the v2-R hybrid plasma-frequency model (GINE network + HistGBM blend).

Usage:  python hybrid_architecture.py [output_dir]
Writes hybrid_architecture.pdf and hybrid_architecture.png (full IEEE page width, 7.16 in).
Only matplotlib is needed.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

W_IN, H_IN = 7.16, 3.45          # IEEE two-column text width; height close to the old 8.5 cm
BASE, SMALL = 8, 7               # title size, body size (pt)

# colour per component: (fill, edge)
C_GRAPH = ("#DCE9F7", "#2F6DB5")
C_TAB = ("#FCE7D2", "#C0661A")
C_FUSE = ("#E9E1F3", "#6A4C9C")
C_GBM = ("#DFF0E3", "#2E7D4A")
C_OUT = ("#F2F2F2", "#4D4D4D")
ARROW = "#333333"


def _box(ax, x0, y0, x1, y1, colors, title, lines=(), title_dy=1.0, line_gap=1.15, lw=0.9):
    fill, edge = colors
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.6",
                                fc=fill, ec=edge, lw=lw, zorder=2))
    cx = (x0 + x1) / 2
    n = len(lines)
    block = title_dy + n * line_gap
    ytop = (y0 + y1) / 2 + block / 2
    ax.text(cx, ytop - 0.45, title, ha="center", va="center", fontsize=BASE,
            fontweight="bold", color="black", zorder=3)
    for i, s in enumerate(lines):
        ax.text(cx, ytop - title_dy - 0.55 - i * line_gap, s, ha="center", va="center",
                fontsize=SMALL, color="black", zorder=3)


def _arrow(ax, p0, p1, style="-|>", ls="-", connection="arc3", lw=0.9):
    ax.annotate("", xy=p1, xytext=p0, zorder=1,
                arrowprops=dict(arrowstyle=style, color=ARROW, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=7,
                                connectionstyle=connection))


def _crystal_icon(ax, cx, cy):
    """Small periodic graph: atoms as circles, bonds within the cutoff as lines."""
    import math
    pts = []
    for i in range(3):
        for j in range(3):
            x = cx + (i - 1) * 1.9 + (j - 1) * 0.95
            y = cy + (j - 1) * 1.65
            pts.append((x, y, (i + j) % 2))
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            d = math.dist(pts[a][:2], pts[b][:2])
            if d < 2.0:
                ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color="#7A7A7A",
                        lw=0.7, zorder=2)
    for x, y, k in pts:
        ax.add_patch(Circle((x, y), 0.42, fc=("#2F6DB5", "#E3A15C")[k], ec="black",
                            lw=0.5, zorder=3))


def draw():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 71.6)
    ax.set_ylim(0, 34.5)
    ax.axis("off")

    # rows (y ranges): graph branch, tabular branch, gradient-boosting branch
    R1 = (21.5, 30.5)
    R2 = (12.0, 18.5)
    R3 = (1.0, 7.5)
    mid = lambda r: (r[0] + r[1]) / 2

    # --- inputs ---------------------------------------------------------------------------
    _crystal_icon(ax, 4.6, mid(R1) + 0.9)
    ax.text(4.6, R1[0] + 0.3, "Crystal structure\n(CIF)", ha="center", va="center",
            fontsize=SMALL)
    _box(ax, 0.4, 7.0, 8.8, 19.0, C_TAB, "Descriptors",
         ["28 tabular", "features", "(electronic,", "layer, symmetry,", "composition)"])

    # --- hybrid GINE network frame ----------------------------------------------------------
    ax.add_patch(FancyBboxPatch((9.6, 10.6), 44.4, 23.3, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="none", ec="#8C8C8C", lw=0.8, ls=(0, (4, 2)), zorder=0))
    ax.text(10.2, 33.0, "Hybrid GINE network (trained end to end)", ha="left", va="center",
            fontsize=SMALL, color="#4D4D4D", style="italic")

    # graph branch
    _box(ax, 10.2, R1[0], 21.9, R1[1], C_GRAPH, "Periodic graph",
         ["Nodes: Z-emb. 96", "+ elem. props 7→96",
          "Edges: r < 5 Å, 36 feat.", "(32 RBF + r/r$_c$ + 3 dir)"])
    _box(ax, 23.1, R1[0], 30.5, R1[1], C_GRAPH, "3 × GINE",
         ["hidden 96", "residual", "+ LayerNorm", "+ dropout"])
    _box(ax, 31.7, R1[0], 41.2, R1[1], C_GRAPH, "Pooling",
         ["mean ∥ max ∥ sum", "∥ attention", "4×96 = 384 → 32", "graph embedding"])
    _arrow(ax, (8.6, mid(R1)), (10.2, mid(R1)))
    _arrow(ax, (21.9, mid(R1)), (23.1, mid(R1)))
    _arrow(ax, (30.5, mid(R1)), (31.7, mid(R1)))

    # tabular branch
    _box(ax, 23.1, R2[0], 41.2, R2[1], C_TAB, "Tabular encoder", ["28 → 64 → 64"])
    _arrow(ax, (8.8, mid(R2)), (23.1, mid(R2)))

    # fusion
    _box(ax, 42.4, R2[0], 47.8, R1[1], C_FUSE, "Fusion",
         ["concat", "32 + 64", "= 96", "", "MLP", "96 → 256", "→ 128"], line_gap=1.3)
    _arrow(ax, (41.2, mid(R1)), (42.4, mid(R1)))
    _arrow(ax, (41.2, mid(R2)), (42.4, mid(R2)))

    # four heads
    hx0, hx1 = 49.2, 53.2
    heads = [("cls x", "$p_x$"), ("cls y", "$p_y$"), ("reg x", "$\\hat z_x$"), ("reg y", "$\\hat z_y$")]
    top, bot = R1[1], R2[0]
    hh = (top - bot - 3 * 0.7) / 4
    centres = []
    for k, (name, sym) in enumerate(heads):
        y1 = top - k * (hh + 0.7)
        y0 = y1 - hh
        ax.add_patch(FancyBboxPatch((hx0, y0), hx1 - hx0, hh, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=C_FUSE[0], ec=C_FUSE[1], lw=0.9, zorder=2))
        ax.text((hx0 + hx1) / 2, (y0 + y1) / 2 + 0.75, name, ha="center", va="center",
                fontsize=SMALL, zorder=3)
        ax.text((hx0 + hx1) / 2, (y0 + y1) / 2 - 0.85, sym, ha="center", va="center",
                fontsize=SMALL, zorder=3)
        centres.append((y0 + y1) / 2)
        _arrow(ax, (47.8, (y0 + y1) / 2), (hx0, (y0 + y1) / 2), lw=0.7)
    ax.text(hx1, 31.7, "each head 128→64→32→1", ha="right", va="center", fontsize=SMALL)

    # loss
    ax.text(31.0, 11.3, "Loss  $L = 0.3\\,L_{\\mathrm{BCE}}(p) + 0.7\\,L_{\\mathrm{Huber}}(\\hat z)$,"
            "   $\\hat z = \\log(1+\\omega)$", ha="center", va="center", fontsize=SMALL)

    # --- gradient-boosting branch ------------------------------------------------------------
    _box(ax, 10.4, R3[0], 53.2, R3[1], C_GBM, "HistGBM ensemble (3 configurations, same 28 descriptors)",
         ["per direction: classifier → $p^{\\mathrm{B}}_d$,   log-regressor → $\\hat z^{\\mathrm{B}}_d$"],
         title_dy=1.3)
    _arrow(ax, (4.6, 7.0), (4.6, mid(R3)), style="-")
    _arrow(ax, (4.6, mid(R3)), (10.4, mid(R3)))

    # --- blend, gate, outputs (right column) ------------------------------------------------
    rx0, rx1 = 56.2, 71.3
    _box(ax, rx0, 21.0, rx1, R1[1] + 2.4, C_OUT, "Blend (d = x, y)",
         ["$\\bar p_d = w_d\\,p^{\\mathrm{G}}_d + (1-w_d)\\,p^{\\mathrm{B}}_d$",
          "$\\bar z_d = w_d\\,\\hat z^{\\mathrm{G}}_d + (1-w_d)\\,\\hat z^{\\mathrm{B}}_d$",
          "$w_d$: GINE weight (validation)", "G: GINE,  B: GBM"], line_gap=1.7, title_dy=1.7)
    _box(ax, rx0, 11.2, rx1, 19.2, C_OUT, "Hard gate",
         ["$\\hat\\omega_d = \\mathbb{1}[\\bar p_d \\geq 0.5]\\,(e^{\\bar z_d} - 1)$",
          "isotropic lattice:", "$\\hat\\omega_x = \\hat\\omega_y$ (mean)"], line_gap=1.45, title_dy=1.6)
    _box(ax, rx0, R3[0], rx1, 9.4, C_OUT, "Outputs",
         ["$\\omega_{P,x}$,  $\\omega_{P,y}$",
          "$A = (\\omega_{P,x}-\\omega_{P,y})/(\\omega_{P,x}+\\omega_{P,y})$"], line_gap=1.5)
    # GINE heads -> blend
    _arrow(ax, (hx1, mid(R1) + 1.0), (rx0, mid(R1) + 1.0))
    # GBM -> blend (right, then up)
    _arrow(ax, (53.2, mid(R3)), (55.0, mid(R3)), style="-")
    _arrow(ax, (55.0, mid(R3)), (55.0, 22.6), style="-")
    _arrow(ax, (55.0, 22.6), (rx0, 22.6))

    _arrow(ax, ((rx0 + rx1) / 2, 21.0), ((rx0 + rx1) / 2, 19.2))
    _arrow(ax, ((rx0 + rx1) / 2, 11.2), ((rx0 + rx1) / 2, 9.4))
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    f = draw()
    f.savefig(out / "hybrid_architecture.pdf")
    f.savefig(out / "hybrid_architecture.png", dpi=600)
    print("saved to", out)
