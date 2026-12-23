"""Optional chart. Run after reproduce.py from the repository root.
Install the plotting dependency first with python -m pip install matplotlib==3.10.8
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def draw():
    z = pd.read_csv("out/substitution.csv")
    z = (
        z.query("period == '2025' and model == 'boost'")
        .set_index("offset")
        .loc[["F1", "F3", "F7"]]
    )
    assert len(z) == 3 and z.n.eq(8760).all()
    plt.rcParams.update(
        {"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42}
    )
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    fig.subplots_adjust(left=0.10, right=0.995, top=0.8, bottom=0.20)
    ax.set_xlim(-255, 426)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0], ["24 h", "72 h", "168 h"])
    ax.set_xticks([-200, -100, 0, 100, 200, 300])
    ax.tick_params(length=0, pad=6)
    for k in ax.spines.values():
        k.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DCE1E6", linewidth=0.6)
    ax.axvline(0, color="#252F37", lw=1)
    for x, txt in [(-117, "Reduced error"), (130, "Increased error"), (368, "Net")]:
        ax.text(x, 2.77, txt, ha="center", va="center", weight="bold")
    for y, r in zip([2, 1, 0], z.itertuples()):
        for v, c in [(-r.better, "#125773"), (r.worse, "#953E26")]:
            ax.barh(y, v, height=0.64, color=c)
            ax.text(
                v / 2,
                y,
                f"{v:+.1f}".replace("-", "−"),
                ha="center",
                va="center",
                color="white",
                weight="bold",
                fontsize=9.25,
            )
        ax.text(
            368,
            y,
            f"{r.net:+.1f}".replace("-", "−"),
            ha="center",
            va="center",
            weight="bold",
        )
    ax.set_xlabel("Contribution to the change in mean absolute error (MW)", labelpad=6)
    for suffix in ("pdf", "png"):
        fig.savefig(
            "out/figure1." + suffix, dpi=600, bbox_inches="tight", pad_inches=0.045
        )
    plt.close(fig)


if __name__ == "__main__":
    draw()
