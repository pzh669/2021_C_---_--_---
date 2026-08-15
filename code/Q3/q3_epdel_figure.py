# -*- coding: utf-8 -*-
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "Q3" / "experiments" / "round1" / "tables"
OUT = ROOT / "results" / "Q3" / "experiments" / "round1" / "figures"
EPSILON = [0.0, 0.005, 0.01, 0.02]
DELTA = [0.001, 0.005, 0.01, 0.02]


def configure_style():
    for family in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
        try:
            matplotlib.font_manager.findfont(family, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [family]
            break
        except Exception:
            continue
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def load_matrix():
    source = pd.read_csv(TABLES / "q3_epdel_sweep.csv")
    pivot = source[source["delta_frac"].isin(DELTA)].pivot(
        index="epsilon", columns="delta_frac", values="n"
    ).reindex(index=EPSILON, columns=DELTA)
    return pivot.to_numpy(float)


def main():
    configure_style()
    matrix = load_matrix()

    fig, ax = plt.subplots(figsize=(10.09, 8.0))
    fig.subplots_adjust(left=0.13, right=0.88, bottom=0.14, top=0.92)
    cmap = ListedColormap(["#B8D9EA", "#5FA5D5", "#06529B"])
    norm = BoundaryNorm([35.5, 36.5, 37.5, 38.5], cmap.N)
    image = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation="nearest",
                      origin="lower", aspect="equal")

    ax.set_xticks(range(4), ["0.1%", "0.5%", "1%", "2%"], fontsize=18)
    ax.set_yticks(range(4), ["0%", "0.5%", "1%", "2%"], fontsize=18)
    ax.set_xlabel("δ（C 类目标相对容忍度）", fontsize=18, labelpad=18)
    ax.set_ylabel("ε（A 类当量可容忍损失）", fontsize=18, labelpad=18)
    ax.tick_params(width=1.5, length=8, pad=10)

    ax.set_xticks(np.arange(-0.5, 4.0, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, 4.0, 1.0), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.25)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for row in range(4):
        for column in range(4):
            value = int(matrix[row, column])
            ax.text(column, row, str(value), ha="center", va="center",
                    fontsize=25, color="white" if value == 38 else "#000000")

    ax.add_patch(Rectangle((1.5, 0.5), 1.0, 1.0, fill=False, edgecolor="#E00000",
                           linewidth=3.0, linestyle=(0, (6, 3)), zorder=5))

    colorbar = fig.colorbar(image, ax=ax, ticks=[36, 37, 38], fraction=0.046, pad=0.045)
    colorbar.ax.set_ylabel("最少启用供应商家数", fontsize=18, rotation=90,
                           rotation_mode="anchor", labelpad=18)
    colorbar.ax.tick_params(labelsize=18, width=1.5, length=8, pad=8)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "q3_epdel_joint.pdf", format="pdf")
    plt.close(fig)
    print(f"输出: {OUT / 'q3_epdel_joint.pdf'}")


if __name__ == "__main__":
    main()
