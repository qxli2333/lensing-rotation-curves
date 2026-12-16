import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paths import DATA, output_dir

DENSITY = DATA / "density/environment.csv"
DENSITY_VETO = DATA / "density/veto.csv"
V2DIR = DATA / "rotation"
COL_WIDTH = 3.35
COLORS = {
    "low30": "#2878B5",
    "middle40": "#6A9F46",
    "high30": "#C83C3C",
    "clean1": "#7E57C2",
    "clean2": "#8C5A4B",
}
LABELS = {
    "low30": "LOW",
    "middle40": "MID",
    "high30": "HIGH",
    "clean1": "1-Mpc veto",
    "clean2": "2-Mpc veto",
}
LINESTYLES = {
    "low30": "-",
    "middle40": "--",
    "high30": "-.",
    "clean1": ":",
    "clean2": (0, (4, 1.4)),
}


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def draw_density(ax, path, samples):
    tab = read_csv(path)
    for key in samples:
        ax.plot(
            tab["Rp_mpc_h70"],
            tab[key],
            label=LABELS[key],
            color=COLORS[key],
            linestyle=LINESTYLES[key],
            linewidth=1.8,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 5.0)
    ax.set_ylim(0.05, 4.0)
    ax.set_ylabel(r"$\Sigma_{\rm BGS}\;[\mathrm{Mpc}^{-2}]$")
    ax.grid(axis="y", color="0.88", linewidth=0.5)
    ax.legend(
        loc="upper right", frameon=False, handlelength=1.9, labelspacing=0.3, borderaxespad=0.45
    )


def draw_v2(ax, samples, offsets):
    for key in samples:
        tab = read_csv(V2DIR / f"{key}_v2.csv")
        ax.errorbar(
            tab["R_mpc_h70"] * 10 ** offsets[key],
            tab["V2_km2_s2"] / 1e4,
            yerr=tab["V2_error"] / 1e4,
            label=LABELS[key],
            color=COLORS[key],
            marker="o",
            markersize=3.0,
            linestyle=LINESTYLES[key],
            linewidth=1.7,
            elinewidth=0.9,
            capsize=1.4,
        )
    ax.axvspan(0.3, 1.0, color="0.7", alpha=0.22, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 1.3)
    ax.set_ylabel(r"$V^2\;[10^4\,\mathrm{km}^2\,\mathrm{s}^{-2}]$")
    ax.grid(axis="y", color="0.88", linewidth=0.5)
    ax.legend(
        loc="lower left", frameon=False, handlelength=1.65, labelspacing=0.3, borderaxespad=0.45
    )


def density_axes_box():
    """Axes size (inches) of the former single-panel density figure."""
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 1.85))
    draw_density(ax, DENSITY, ("low30", "middle40", "high30"))
    ax.set_xlabel(r"$R_p\;[\mathrm{Mpc}]$")
    fig.tight_layout(pad=0.25)
    pos = ax.get_position()
    plt.close(fig)
    return pos.x0 * COL_WIDTH, pos.width * COL_WIDTH, pos.y0 * 1.85, pos.height * 1.85


def main():
    setup_style()
    left, width, bottom_margin, height = density_axes_box()
    gap_x = left + 0.02  # room for the right column y label
    gap_y = 0.08  # rows share the x axis of each column
    top_margin = 0.05
    fig_w = left + 2 * width + gap_x + 0.05
    fig_h = bottom_margin + 2 * height + gap_y + top_margin
    fig = plt.figure(figsize=(fig_w, fig_h))

    def add(x0, y0):
        return fig.add_axes([x0 / fig_w, y0 / fig_h, width / fig_w, height / fig_h])

    xl, xr = left, left + width + gap_x
    yb, yt = bottom_margin, bottom_margin + height + gap_y
    d_env, v_env, d_veto, v_veto = add(xl, yt), add(xr, yt), add(xl, yb), add(xr, yb)

    draw_density(d_env, DENSITY, ("low30", "middle40", "high30"))
    draw_density(d_veto, DENSITY_VETO, ("clean1", "clean2"))
    draw_v2(
        v_env, ("low30", "middle40", "high30"), {"low30": -0.018, "middle40": 0.0, "high30": 0.018}
    )
    v_env.set_ylim(-0.2, 4.5)
    v_env.text(
        0.36,
        0.925,
        "fit interval",
        fontsize=6.2,
        color="0.32",
        transform=v_env.get_xaxis_transform(),
    )
    draw_v2(v_veto, ("clean1", "clean2"), {"clean1": -0.008, "clean2": 0.008})
    v_veto.set_ylim(2.8, 8.0)
    for ax in (d_env, v_env):
        ax.tick_params(labelbottom=False)
    d_veto.set_xlabel(r"$R_p\;[\mathrm{Mpc}]$")
    v_veto.set_xlabel(r"$R\;[\mathrm{Mpc}]$")
    for ax in (d_env, v_env, d_veto, v_veto):
        ax.yaxis.set_label_coords(-0.115, 0.5)

    for ext in ("pdf",):
        fig.savefig(
            output_dir() / f"density_v2_env_veto.{ext}",
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
