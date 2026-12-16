import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paths import DATA, output_dir

TOP = ["LOW", "MID", "1-Mpc veto", "2-Mpc veto"]
COLOURS = {
    "LOW": "#2878B5",
    "MID": "#5E9A3C",
    "1-Mpc veto": "#7B4EA3",
    "2-Mpc veto": "#A0522D",
    "HIGH": "#C83C3C",
    "KiDS photometric isolation": "#333333",
}
HEADERS = {"KiDS photometric isolation": "KiDS-1000"}


def draw(data):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    order = TOP + ["HIGH", "KiDS photometric isolation"]
    y, ypos, blocks, headers = 0.0, [], {}, []
    gap = 0.7
    sep_y = None
    for block in order:
        members = [d for d in data if d["block"] == block]
        if block in HEADERS:
            headers.append((y, block))
            y += 1.0
        start = y
        for d in members:
            ypos.append((y, d))
            y += 1.0
        blocks[block] = (start, y - 1.0)
        if block == TOP[-1]:
            sep_y = y - 1.0 + (gap + 1.0) / 2
            y += gap + 1.1
        else:
            y += gap
    fig, ax = plt.subplots(figsize=(7.0, 5.9 - 0.2))
    fig.subplots_adjust(left=0.31, right=0.985, top=0.958, bottom=0.075)
    ax.axvline(0.0, color="0.35", lw=0.8, ls="--", zorder=1)
    for block, (a, b) in blocks.items():
        if block in HEADERS:
            continue
        fid = [d for yy, d in ypos if d["block"] == block and d["fiducial"]][0]
        ax.fill_betweenx(
            [a - 0.45, b + 0.45],
            fid["b"] - fid["b_error"],
            fid["b"] + fid["b_error"],
            color=COLOURS[block],
            alpha=0.10,
            lw=0,
            zorder=0,
        )
        if fid["nfw_pred"] is not None:
            ax.vlines(fid["nfw_pred"], a - 0.45, b + 0.45, color="black", lw=1.1, zorder=4)
    for yy, d in ypos:
        c = COLOURS[d["block"]]
        kind = d["kind"]
        if kind == "fiducial":
            mk, ms, mfc, lw = "o", 4.6, c, 1.3
        else:
            mk, ms, mfc, lw = "o", 3.3, "white", 0.9
        ax.errorbar(
            d["b"],
            yy,
            xerr=d["b_error"],
            fmt=mk,
            ms=ms,
            mfc=mfc,
            mec=c,
            color=c,
            elinewidth=lw,
            capsize=1.3,
            capthick=lw * 0.8,
            zorder=3,
        )
    ax.axhline(sep_y, color="black", lw=1.1, zorder=2)
    ticks = [yy for yy, _ in ypos] + [yy for yy, _ in headers]
    labels = [d["label"] for _, d in ypos] + [HEADERS[b] for _, b in headers]
    colours = [COLOURS[d["block"]] for _, d in ypos] + [COLOURS[b] for _, b in headers]
    bold = [d["fiducial"] and d["block"] in TOP + ["HIGH"] for _, d in ypos] + [True] * len(headers)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    for tick, c, bb in zip(ax.get_yticklabels(), colours, bold):
        tick.set_color(c)
        if bb:
            tick.set_fontweight("bold")
            tick.set_fontsize(7.0)
    ax.set_ylim(y - gap + 0.2, -1.9)
    ax.set_xlim(-5.7, 3.7)
    ax.set_xlabel(
        r"$b=\mathrm{d}V^2/\mathrm{d}\ln R$ over $0.3<R/\mathrm{Mpc}<1$  $[10^4\,\mathrm{km^2\,s^{-2}}]$"
    )
    ax.grid(axis="x", color="0.9", lw=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.text(
        -5.6,
        sep_y - 0.4,
        "isolated and low-density",
        ha="left",
        va="bottom",
        fontsize=6.8,
        color="0.2",
        style="italic",
    )
    ax.text(
        -5.6,
        sep_y + 0.4,
        "dense or photometrically isolated",
        ha="left",
        va="top",
        fontsize=6.8,
        color="0.2",
        style="italic",
    )
    ax.text(
        0.0,
        1.004,
        "flat",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="0.3",
    )
    handles = [
        Line2D([], [], marker="o", ls="", ms=4.6, mfc="0.3", mec="0.3", label="fiducial"),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=3.3,
            mfc="white",
            mec="0.3",
            label="analysis or selection variation",
        ),
        Line2D(
            [],
            [],
            marker="|",
            ls="",
            ms=9,
            mew=1.1,
            color="black",
            label="inner-fit NFW prediction",
        ),
    ]
    high_start = blocks["HIGH"][0]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-5.6, high_start + 1.6),
        bbox_transform=ax.transData,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.8",
        handletextpad=0.3,
        borderpad=0.4,
        labelspacing=0.3,
    )
    fig.savefig(output_dir() / "b_forest_nfwlines.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads((DATA / "fits/slope_variations.json").read_text()))
