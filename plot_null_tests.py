import json


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from paths import DATA, output_dir

TEXT_WIDTH = 6.95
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
LINESTYLES = {"low30": "-", "middle40": "--", "high30": "-."}
XLIM = (0.052, 5.2)


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6.5,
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


def pinv(c):
    return np.linalg.pinv(c, rcond=1e-10)


def recover_second_component(total_signal, total_cov, first_signal, first_cov):
    """Recover the second input to an inverse-covariance combination."""
    tp, fp = pinv(total_cov), pinv(first_cov)
    second_cov = pinv(tp - fp)
    return second_cov @ (tp @ total_signal - fp @ first_signal), second_cov


from random_null import profile


def random_signal(sample):
    r, y, c, _ = profile(sample)
    return r, y, np.sqrt(np.diag(c))


def style_axis(ax, zero_colour="0.35"):
    ax.axhline(0, color=zero_colour, linewidth=0.6, zorder=0)
    ax.axvspan(0.3, 1.0, color="0.75", alpha=0.18, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.grid(axis="y", color="0.89", linewidth=0.45)


def tag(ax, text, loc="upper left"):
    x, ha = (0.03, "left") if loc == "upper left" else (0.97, "right")
    ax.text(x, 0.9, text, transform=ax.transAxes, ha=ha, va="top", fontsize=6.3, color="0.15")


def main():
    setup_style()
    random_p = json.loads((DATA / "fits/random_null.json").read_text())["samples"]
    floor = json.loads((DATA / "fits/shear_systematics.json").read_text())["physical_bound"]

    fig = plt.figure(figsize=(TEXT_WIDTH, 5.0))
    grid = fig.add_gridspec(4, 3, height_ratios=[2.6, 0.95, 0.95, 0.95], hspace=0.08, wspace=0.08)
    samples = ("low30", "middle40", "high30")
    top = [fig.add_subplot(grid[0, c]) for c in range(3)]
    cross = [fig.add_subplot(grid[1, c], sharex=top[c]) for c in range(3)]
    rand = [fig.add_subplot(grid[2, c], sharex=top[c]) for c in range(3)]
    veto = [fig.add_subplot(grid[3, c], sharex=top[c]) for c in range(2)]
    floor_ax = fig.add_subplot(grid[3, 2])

    for c, sample in enumerate(samples):
        # Row 1: source consistency of the tangential signal.
        total = read_csv(DATA / "lensing/combined" / f"{sample}_delta_sigma.csv")
        decade = read_csv(DATA / "lensing/decade" / sample / "delta_sigma.csv")
        total_cov = np.load(DATA / "lensing/combined" / f"{sample}_delta_sigma_covariance.npy")
        decade_cov = np.load(DATA / "lensing/decade" / sample / "delta_sigma_covariance.npy")
        des, des_cov = recover_second_component(
            np.asarray(total["signal"]), total_cov, np.asarray(decade["ds"]), decade_cov
        )
        r = np.asarray(total["R_mpc_h70"])
        ax = top[c]
        for signal, cov, label, colour, marker, ls, off in (
            (np.asarray(total["signal"]), total_cov, "Combined", "0.12", "o", "-", 0.0),
            (np.asarray(decade["ds"]), decade_cov, "DECADE", "#2878B5", "s", "--", -0.014),
            (des, des_cov, "DES Y3", "#D77B29", "D", ":", 0.014),
        ):
            ax.errorbar(
                r * 10**off,
                r * signal,
                yerr=r * np.sqrt(np.clip(np.diag(cov), 0, None)),
                label=label,
                color=colour,
                marker=marker,
                markersize=2.5,
                linestyle=ls,
                linewidth=1.25,
                elinewidth=0.7,
                capsize=1.0,
            )
        style_axis(ax)
        ax.set_ylim(-12.2, 5.6)
        ax.set_title(LABELS[sample])

        # Row 2: combined cross component.
        cr = read_csv(DATA / "lensing/combined" / f"{sample}_cross_sigma.csv")
        bx = cross[c]
        bx.errorbar(
            cr["R_mpc_h70"],
            cr["R_mpc_h70"] * cr["signal"],
            yerr=cr["R_mpc_h70"] * cr["error"],
            color=COLORS[sample],
            marker="o",
            markersize=2.2,
            linestyle=LINESTYLES[sample],
            linewidth=1.1,
            elinewidth=0.7,
            capsize=0.8,
        )
        style_axis(bx, "0.25")
        bx.set_ylim(-1.6, 2.1)
        tag(bx, "cross")

        # Row 3: signal around random points.
        rr, rs, re = random_signal(sample)
        rx = rand[c]
        rx.errorbar(
            rr,
            rr * rs,
            yerr=rr * re,
            fmt="o",
            color=COLORS[sample],
            ms=2.2,
            elinewidth=0.7,
            capsize=0.8,
        )
        style_axis(rx)
        p = random_p[sample]["combined"]["primary"]["p_value"]
        tag(rx, rf"random, $p_{{\rm pri}}={p:.3f}$")

    # Row 4: random-point signal of the veto samples.
    for c, sample in enumerate(("clean1", "clean2")):
        rr, rs, re = random_signal(sample)
        vx = veto[c]
        vx.errorbar(
            rr,
            rr * rs,
            yerr=rr * re,
            fmt="o",
            color=COLORS[sample],
            ms=2.2,
            elinewidth=0.7,
            capsize=0.8,
        )
        style_axis(vx)
        p = random_p[sample]["combined"]["primary"]["p_value"]
        tag(vx, rf"{LABELS[sample]} random, $p_{{\rm pri}}={p:.3f}$")
        vx.set_xlabel(r"$R\;[\mathrm{Mpc}]$")

    # Common y-range for all random-point panels.
    lim = max(abs(v) for a in rand + veto for v in a.get_ylim())
    for a in rand + veto:
        a.set_ylim(-lim, 1.5 * lim)  # headroom for the panel labels

    # Bottom-right: matter-density floor.
    fx = floor_ax
    for sample, marker, off in (("low30", "o", -0.008), ("clean1", "s", 0.008)):
        fit = floor[sample]["constrained_profile"]
        lo, hi = np.asarray(fit["range_mpc_h70"], float)
        table = read_csv(DATA / "rotation" / f"{sample}_v2.csv")
        sel = (table["R_mpc_h70"] >= lo - 1e-8) & (table["R_mpc_h70"] <= hi + 1e-8)
        rad = np.asarray(table["R_mpc_h70"])[sel]
        fx.errorbar(
            rad * 10**off,
            np.asarray(fit["measured_v2"]) / 1e4,
            yerr=np.asarray(table["V2_error"])[sel] / 1e4,
            color=COLORS[sample],
            marker=marker,
            linestyle="none",
            markersize=2.4,
            elinewidth=0.7,
            capsize=0.8,
        )
        fx.plot(
            rad,
            np.asarray(fit["nearest_physical_v2"]) / 1e4,
            color=COLORS[sample],
            linestyle="--",
            linewidth=1.1,
        )
    fx.set_xscale("log")
    fx.set_xlim(0.32, 1.22)
    fx.set_ylim(-0.3, 5.6)
    fx.set_xticks([0.4, 0.6, 0.8, 1.0])
    fx.xaxis.set_major_formatter(mticker.ScalarFormatter())
    fx.xaxis.set_minor_formatter(mticker.NullFormatter())
    fx.yaxis.tick_right()
    fx.yaxis.set_label_position("right")
    fx.set_ylabel(r"$V^2\;[10^4\,\mathrm{km^2\,s^{-2}}]$", fontsize=6.5)
    fx.grid(axis="y", color="0.89", linewidth=0.45)
    fx.set_xlabel(r"$R\;[\mathrm{Mpc}]$")
    fx.text(0.03, 0.06, "density floor", transform=fx.transAxes, fontsize=6.3, color="0.15")
    fx.text(
        0.97,
        0.9,
        "1-Mpc veto",
        transform=fx.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        color=COLORS["clean1"],
    )
    fx.text(
        0.97,
        0.47,
        "LOW",
        transform=fx.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        color=COLORS["low30"],
    )

    # Axis labels and tick visibility.
    for row in (top, cross, rand):
        for a in row:
            plt.setp(a.get_xticklabels(), visible=False)
    for row in (top, cross, rand, veto):
        for a in row[1:]:
            plt.setp(a.get_yticklabels(), visible=False)
    for c in (1, 2):
        top[c].sharey(top[0])
        cross[c].sharey(cross[0])
        rand[c].sharey(rand[0])
    veto[1].sharey(veto[0])
    top[0].set_ylabel(r"$R\,\Delta\Sigma\;[\mathrm{Mpc}\,M_\odot\,\mathrm{pc}^{-2}]$")
    fig.text(
        0.055,
        0.30,
        r"$R\,\Delta\Sigma_\times$ or $R\,\Delta\Sigma_{\rm random}$"
        "\n"
        r"$[\mathrm{Mpc}\,M_\odot\,\mathrm{pc}^{-2}]$",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
    )
    top[0].legend(
        loc="lower left", frameon=False, handlelength=1.6, labelspacing=0.25, borderaxespad=0.35
    )

    for ext in (".pdf",):
        fig.savefig(
            output_dir() / f"lensing_null_tests{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
