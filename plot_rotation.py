"""KiDS isolation, halo fits and the redshift-injection comparison."""
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from paths import DATA, output_dir
from halo_models import fit_predict, nfw

KIDS = DATA / "kids"
INJ = DATA / "redshift_injection"
REDSHIFTS = json.loads((DATA / "rotation/effective_redshifts.json").read_text())
SAMPLES = [
    ("low30", "LOW"),
    ("middle40", "MID"),
    ("high30", "HIGH"),
    ("clean1", "1-Mpc veto"),
    ("clean2", "2-Mpc veto"),
]


def draw_model_panel(ax, sample, title):
    z = REDSHIFTS[sample]
    d = np.genfromtxt(DATA / "rotation" / f"{sample}_v2.csv", delimiter=",", names=True)
    r = np.asarray(d["R_mpc_h70"])
    y = np.asarray(d["V2_km2_s2"])
    C = np.load(DATA / "rotation" / f"{sample}_v2_covariance.npy")
    rn = fit_predict(y, C, r, "NFW", z)[0]["parameters"]
    rs = fit_predict(y, C, r, "SIS", z)[0]["parameters"]
    shown = r < 1
    rr = r[shown]
    ax.axvspan(0.3, 1, color=".75", alpha=0.20, zorder=0)
    ax.errorbar(
        rr,
        y[shown] / 1e4,
        np.sqrt(np.diag(C))[shown] / 1e4,
        fmt="o",
        color=".12",
        ms=2.7,
        elinewidth=0.75,
        capsize=1.0,
        label="Measured",
    )
    ax.plot(
        rr,
        nfw(rr, [rn["log10_M200c_Msun"], np.log10(rn["concentration"])], z) / 1e4,
        color="#2878B5",
        lw=2.0,
        label="Inner-fit NFW",
    )
    ax.axhline(rs["V2_constant"] / 1e4, color="#C83C3C", lw=2.0, ls="--", label="Inner-fit SIS")
    ax.axvline(0.3, color=".35", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(rr.min() * 0.92, 1)
    ax.set_ylim(*((0.2, 4.5) if sample in ("low30", "middle40", "high30") else (3.0, 8.0)))
    ax.set_title(title)
    ax.grid(axis="y", color=".88", lw=0.45)
    return rn, rs


def errorbar_series(ax, path, label, color, marker, ls, sig, err, ms=3.6, lw=2.0):
    t = np.genfromtxt(path, delimiter=",", names=True)
    if not (np.isfinite(t[sig]).all() and np.isfinite(t[err]).all()):
        raise ValueError(f"Non-finite plotted values in {path}")
    ax.errorbar(
        t["R_mpc_h70"],
        t[sig] / 1e4,
        yerr=t[err] / 1e4,
        label=label,
        color=color,
        marker=marker,
        markersize=ms,
        linestyle=ls,
        linewidth=lw,
        elinewidth=0.85,
        capsize=1.5,
        zorder=3,
    )


def fig_kids():
    """Former left panel of the MNRAS Figure 1, same styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    errorbar_series(
        ax,
        KIDS / "mistele_v2.csv",
        "Mistele isolated",
        "#7E57C2",
        "o",
        "-",
        "V2_km2_s2",
        "V2_km2_s2_error",
    )
    errorbar_series(
        ax,
        KIDS / "control_v2.csv",
        "Matched control",
        "#C56312",
        "s",
        "--",
        "V2_km2_s2",
        "V2_km2_s2_error",
    )
    ax.axvspan(0.3, 1, color="0.6", alpha=0.13, zorder=0)
    ax.set(
        xscale="log",
        xlim=(0.05, 1.3),
        ylim=(1.5, 8.0),
        xlabel=r"$R\;[\mathrm{Mpc}]$",
        ylabel=r"$V^2\;[10^4\,\mathrm{km}^2\,\mathrm{s}^{-2}]$",
    )
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_title("KiDS: isolation selection", loc="left", pad=5)
    ax.grid(axis="y", color="0.88", linewidth=0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(
        loc="upper left", frameon=False, handlelength=2.4, borderaxespad=0.5, labelspacing=0.6
    )
    fig.tight_layout(pad=0.55)
    stem = output_dir() / "kids_isolation_selection"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


def draw_injection_panel(ax):
    """Former right panel of the MNRAS Figure 1, restyled for a 2x3 grid cell."""
    t = np.genfromtxt(KIDS / "mistele_v2.csv", delimiter=",", names=True)
    ax.plot(
        t["R_mpc_h70"],
        t["V2_km2_s2"] / 1e4,
        color="0.4",
        alpha=0.4,
        lw=2.0,
        zorder=1,
        label="KiDS Mistele isolated",
    )
    errorbar_series(
        ax,
        INJ / "v2_spec.csv",
        "Spectroscopic",
        "#2878B5",
        "o",
        "-",
        "profile",
        "error",
        ms=2.7,
        lw=1.6,
    )
    errorbar_series(
        ax,
        INJ / "v2_noisy.csv",
        "KiDS-like errors",
        "#C56312",
        "s",
        "--",
        "profile",
        "error",
        ms=2.7,
        lw=1.6,
    )
    ax.axvspan(0.3, 1, color=".75", alpha=0.20, zorder=0)
    ax.axvline(0.3, color=".35", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 1.3)
    ax.set_ylim(0.5, 4.4)
    ax.set_title("Redshift-error injection")
    ax.grid(axis="y", color=".88", lw=0.45)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(r"$V^2\ [10^4\,{\rm km^2\,s^{-2}}]$")
    ax.set_xlabel(r"$R\ [{\rm Mpc}]$")
    h, l = ax.get_legend_handles_labels()
    ax.legend(
        h[1:] + h[:1],
        l[1:] + l[:1],
        loc="lower left",
        frameon=False,
        fontsize=6,
        handlelength=1.8,
        labelspacing=0.1,
        borderaxespad=0.25,
    )
    ax.text(
        0.04,
        0.96,
        r"$\sigma_z=0.018(1+z)$",
        ha="left",
        va="top",
        transform=ax.transAxes,
        fontsize=6.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.0},
    )


def fig_nfwsis():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, grid = plt.subplots(2, 3, figsize=(6.95, 3.6))
    axs = grid.ravel()
    for ax, (sample, title) in zip(axs[:5], SAMPLES):
        draw_model_panel(ax, sample, title)
    draw_injection_panel(axs[5])
    for ax in (axs[0], axs[3]):
        ax.set_ylabel(r"$V^2\ [10^4\,{\rm km^2\,s^{-2}}]$")
    for ax in axs[3:5]:
        ax.set_xlabel(r"$R\ [{\rm Mpc}]$")
    for ax in axs[:3]:
        ax.tick_params(labelbottom=False)
    for ax in (axs[1], axs[2], axs[4]):
        ax.tick_params(labelleft=False)
    axs[0].legend(
        loc="lower left", frameon=False, handlelength=2.0, labelspacing=0.25, borderaxespad=0.35
    )
    fig.subplots_adjust(left=0.075, right=0.93, bottom=0.10, top=0.95, hspace=0.22, wspace=0.12)
    stem = output_dir() / "inner_fit_nfw_sis_injection"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    fig_kids()
    fig_nfwsis()
