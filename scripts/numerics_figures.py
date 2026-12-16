"""Figures of the numerical section.

Inputs: the compact tables in reproducibility/data/numerics/ and nothing else.
Outputs: figures/numerics/fig_{coefficients,structure,components,physical,tails,rates,transfer}.{pdf,png}
and figures/numerics/manifest.json (input tables with sha256 per figure).

Run with  MPLBACKEND=Agg python3 scripts/numerics_figures.py
"""

import json
import math
import os
import sys

import matplotlib
import matplotlib.cm
import matplotlib.colors

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, NullLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numerics_data as D  # noqa: E402

OUT = os.path.join(D.ROOT, "figures", "numerics")

# --------------------------------------------------------------------------
# Shared style.
# --------------------------------------------------------------------------
INK = "#191919"
GUIDE = "#9c9c9c"
SIZE_COLORS = {16: "#84b9f3", 64: "#338ced", 256: "#1b64be", 1024: "#0e3d7e"}
C_THR, C_NAIVE, C_SUPP = "#257de0", "#f47230", "#00b894"
# Colour for curves that are neither the thresholded nor the naive method (canary, learning time);
# orange / dashed / open squares are reserved for the naive method.
C_OTHER = "#7a52b3"
C_FOUND, C_MISSED, C_SPUR = INK, "#f47230", "#dc3c3d"
LW, MS, GUIDE_LW = 1.3, 4.5, 0.8
WIDTH = 6.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "lines.linewidth": LW,
    "lines.markersize": MS,
    "legend.frameon": False,
    "legend.handlelength": 2.2,
    "pdf.fonttype": 42,
    "savefig.dpi": 200,
    "path.simplify": False,
})

PDF_META = {"Creator": None, "Producer": None, "CreationDate": None}
PNG_META = {"Software": None}


def panel_label(ax, s, dx=-30, dy=4):
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", ha="left", va="bottom", fontsize=9, color=INK)


def log_axis(ax, which="both"):
    for name in (("x", "y") if which == "both" else (which,)):
        axis = ax.xaxis if name == "x" else ax.yaxis
        axis.set_major_locator(LogLocator(base=10, numticks=12))
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
        axis.set_minor_formatter(NullFormatter())


def guide(ax, x, y, label=None, lx=None, ly=None, ls=":", **kw):
    ax.plot(x, y, color=GUIDE, lw=GUIDE_LW, ls=ls, zorder=1)
    if label:
        ax.text(lx, ly, label, color=INK, fontsize=7, **kw)


def screen_angle(ax, x0, y0, x1, y1):
    """On-page angle (degrees) of the data segment (x0,y0)-(x1,y1); limits must be final."""
    p0 = ax.transData.transform((x0, y0))
    p1 = ax.transData.transform((x1, y1))
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata=PDF_META)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, metadata=PNG_META)
    plt.close(fig)


def spread_log(values, min_ratio):
    """Label heights for `values` on a log axis: same order, neighbours at least `min_ratio` apart."""
    order = np.argsort(values)
    logs = np.log(np.asarray(values, float)[order])
    gap = math.log(min_ratio)
    for _ in range(100):
        moved = False
        for i in range(len(logs) - 1):
            short = gap - (logs[i + 1] - logs[i])
            if short > 1e-12:
                logs[i] -= short / 2
                logs[i + 1] += short / 2
                moved = True
        if not moved:
            break
    out = np.empty(len(logs))
    out[order] = np.exp(logs)
    return out


def pow10(N):
    e = int(round(math.log10(N)))
    m = N / 10 ** e
    if abs(m - 1) < 1e-9:
        return rf"10^{{{e}}}"
    return rf"{m:g}\times 10^{{{e}}}"


# --------------------------------------------------------------------------
# F1: coefficient learning
# --------------------------------------------------------------------------

def fig_coefficients():
    S = D.summary("coef_grid")
    ns = D.sizes("coef_grid")
    Ns = D.checkpoints("coef_grid")
    nmax, Nmax = ns[-1], Ns[-1]
    Na = np.array(Ns, float)

    fig = plt.figure(figsize=(WIDTH, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.12], wspace=0.42,
                          left=0.075, right=0.985, bottom=0.17, top=0.93)

    # (a) E_loc against N
    ax = fig.add_subplot(gs[0, 0])
    for n in ns:
        y = np.array([S[(n, N)]["loc1_phys_thr_mean"] for N in Ns])
        e = np.array([S[(n, N)]["loc1_phys_thr_sem"] for N in Ns])
        ax.errorbar(Na, y, yerr=e, color=SIZE_COLORS[n], marker="o", ms=MS, ls="-", lw=LW,
                    capsize=0, elinewidth=0.8, zorder=4)
    for n in ns:
        y = np.array([S[(n, N)]["loc1_phys_naive_mean"] for N in Ns])
        ax.plot(Na, y, color=C_NAIVE, marker="s", ms=MS - 0.5, mfc="white", mew=0.9, ls="--", lw=LW, zorder=3)
        ax.text(Na[-1] * 1.35, y[-1], rf"$n={n}$", fontsize=6.5, va="center", ha="left", color=INK)
    y = np.array([S[(nmax, N)]["loc1_phys_supp_mean"] for N in Ns])
    ax.plot(Na, y, color=C_SUPP, marker="D", ms=MS - 0.8, ls="-.", lw=LW, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax)
    ax.set_xlim(6e4, 6e8)
    ax.set_ylim(3e-3, 1e5)
    ang = screen_angle(ax, 1e5, 1.0, 1e7, 0.1)
    xg = np.array([3e6, 3e8])
    yg = 0.3 * S[(nmax, Nmax)]["loc1_phys_supp_mean"] * np.sqrt(Nmax / xg)
    guide(ax, xg, yg, r"$\propto N^{-1/2}$", 3.2e6, yg[0] * 0.3, ls="-", va="top")
    ax.text(1.0e5, S[(nmax, Ns[0])]["loc1_phys_naive_mean"] * 1.6, "naive Alg. 1", fontsize=7,
            rotation=ang, rotation_mode="anchor", ha="left", va="bottom")
    ax.text(1.1e5, 7.5, "thresholded", fontsize=7, ha="left", va="bottom")
    ax.set_xlabel(r"channel uses $N$")
    ax.set_ylabel(r"$E_{\mathrm{loc}}$")
    hs = [Line2D([], [], color=SIZE_COLORS[n], marker="o", ms=MS, lw=LW, label=rf"$n={n}$") for n in ns]
    hs += [Line2D([], [], color=C_NAIVE, marker="s", ms=MS - 0.5, mfc="white", ls="--", lw=LW, label="naive"),
           Line2D([], [], color=C_SUPP, marker="D", ms=MS - 0.8, ls="-.", lw=LW, label=rf"supp., $n={nmax}$")]
    ax.legend(handles=hs, loc="lower left", handlelength=2.0, borderaxespad=0.1, labelspacing=0.2,
              fontsize=6.3)
    panel_label(ax, "(a)")

    # (b) E_loc against n at three N
    ax = fig.add_subplot(gs[0, 1])
    nsa = np.array(ns, float)
    Nsel = Ns[-3:]
    marks = ["^", "s", "o"]
    # End labels are spread apart where the curves end closer together than a line of text.
    ends = {key: spread_log([S[(ns[-1], N)][f"loc1_phys_{key}_mean"] for N in Nsel], 2.4) for key in ("naive", "thr")}
    for k, (N, mk) in enumerate(zip(Nsel, marks)):
        y = np.array([S[(n, N)]["loc1_phys_naive_mean"] for n in ns])
        ax.plot(nsa, y, color=C_NAIVE, marker=mk, ms=MS, mfc="white", mew=0.9, ls="--", lw=LW, zorder=3)
        ax.text(nsa[-1] * 1.25, ends["naive"][k], rf"${pow10(N)}$", fontsize=6.5, va="center")
        y = np.array([S[(n, N)]["loc1_phys_thr_mean"] for n in ns])
        e = np.array([S[(n, N)]["loc1_phys_thr_sem"] for n in ns])
        ax.errorbar(nsa, y, yerr=e, color=C_THR, marker=mk, ms=MS, ls="-", lw=LW, elinewidth=0.8, zorder=4)
        ax.text(nsa[-1] * 1.25, ends["thr"][k], rf"${pow10(N)}$", fontsize=6.5, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax, "y")
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(nsa[0] / 1.5, nsa[-1] * 3.2)
    ax.set_ylim(3e-3, 1e5)
    y1 = S[(ns[0], Nsel[-1])]["loc1_phys_thr_mean"] * 25
    guide(ax, nsa, y1 * nsa / nsa[0])
    ax.text(nsa[0] * 2.0, y1 * 2.0 * 1.25, "slope 1", fontsize=7, rotation=screen_angle(ax, 16, 1, 256, 16),
            rotation_mode="anchor", ha="left", va="bottom")
    y0 = S[(ns[0], Nsel[-1])]["loc1_phys_thr_mean"] * 0.45
    guide(ax, nsa, [y0] * len(ns), "slope 0", nsa[0] * 1.0, y0 * 0.85, va="top")
    for key, word in (("naive", "naive"), ("thr", "thresholded")):   # clear of the first marker
        ax.annotate(word, xy=(nsa[0], S[(ns[0], Nsel[0])][f"loc1_phys_{key}_mean"]), xytext=(-3, 5),
                    textcoords="offset points", fontsize=7, ha="left", va="bottom")
    ax.set_xlabel(r"qubits $n$")
    ax.set_ylabel(r"$E_{\mathrm{loc}}$")
    hs = [Line2D([], [], color=C_THR, ls="-", lw=LW, label="thresholded"),
          Line2D([], [], color=C_NAIVE, ls="--", lw=LW, label="naive Alg. 1"),
          Line2D([], [], ls="none", label=" ")]
    hs += [Line2D([], [], color=INK, marker=mk, ls="none", ms=MS, mfc="white", label=rf"$N={pow10(N)}$")
           for N, mk in zip(Nsel, marks)]
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.0, 1.03), handlelength=1.8,
              labelspacing=0.2, borderaxespad=0.1, ncol=2, fontsize=6.0, columnspacing=0.8)
    panel_label(ax, "(b)")

    # (c) learned against true, largest n and N, faceted by class
    rows = [r for r in D.read("physical_coef_grid.tsv") if r["n"] == nmax and r["replicate"] == 1]
    classes = [("field", r"field $h$"), ("coupling", r"coupling $J$"),
               ("bond_dephasing", r"bond deph. $\gamma$"), ("damping", r"damping $\kappa$")]
    sub = gs[0, 2].subgridspec(2, 2, wspace=0.42, hspace=0.75)
    for k, (cls, title) in enumerate(classes):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        t = np.array([r["truth"] for r in rows if r["class"] == cls])
        e = np.array([r["est_thresholded"] for r in rows if r["class"] == cls])
        lo = min(t.min(), e.min())
        hi = max(t.max(), e.max())
        pad = 0.08 * (hi - lo)
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, color=GUIDE, lw=GUIDE_LW, zorder=1)
        ax.plot(t, e, ls="none", marker="o", ms=2.0, mew=0, color=C_THR, alpha=0.55, zorder=3)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.locator_params(axis="y", nbins=3)
        ax.locator_params(axis="x", nbins=2)
        ax.set_title(title, fontsize=6.3, pad=2)
        if k == 0:
            panel_label(ax, "(c)", dx=-26)
        if k // 2 == 1:
            ax.set_xlabel("true", fontsize=7, labelpad=1)
        if k % 2 == 0:
            ax.set_ylabel("learned", fontsize=7, labelpad=1)
    save(fig, "fig_coefficients")


# --------------------------------------------------------------------------
# F2: structure learning
# --------------------------------------------------------------------------
GRAPH_N, GRAPH_REP, GRAPH_SEED = 64, 1, 7


def fig_structure():
    # Okabe-Ito colors encode the two error types throughout this figure.
    missed_color, spurious_color = "#D55E00", "#0072B2"
    rows = D.metrics("struct_rr3")
    ns = D.sizes("struct_rr3")
    Ns = D.checkpoints("struct_rr3")
    Na = np.array(Ns, float)
    edges = [r for r in D.read("edges_struct_rr3.tsv") if r["n"] == GRAPH_N and r["replicate"] == GRAPH_REP]
    true_edges = sorted({(r["i"], r["j"]) for r in edges if r["status"] in ("found", "missed")})
    G = nx.Graph()
    G.add_nodes_from(range(1, GRAPH_N + 1))
    G.add_edges_from(true_edges)
    pos = nx.spring_layout(G, seed=GRAPH_SEED, iterations=400)

    # three checkpoints: last with no edge found, first with some found, first with all found
    st = {N: {(r["i"], r["j"]): r["status"] for r in edges if r["N"] == N} for N in Ns}
    nfound = {N: sum(v == "found" for v in st[N].values()) for N in Ns}
    allf = [N for N in Ns if nfound[N] == len(true_edges)]
    some = [N for N in Ns if 0 < nfound[N] < len(true_edges)]
    none = [N for N in Ns if nfound[N] == 0]
    gN = [max(none), min(some) if some else Ns[len(Ns) // 2], min(allf)]

    fig = plt.figure(figsize=(WIDTH, 4.65))
    top = fig.add_gridspec(1, 3, left=0.01, right=0.99, top=0.95, bottom=0.57, wspace=0.03)
    bot = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.447, bottom=0.145, wspace=0.20)

    style = {"found": (C_FOUND, "-", 0.9), "missed": (missed_color, (0, (3, 1.6)), 0.9),
             "spurious": (spurious_color, (0, (1, 1.2)), 1.1)}
    xy = np.array([pos[v] for v in G.nodes()])
    for k, N in enumerate(gN):
        ax = fig.add_subplot(top[0, k])
        counts = {"found": 0, "missed": 0, "spurious": 0}
        for (i, j), s in sorted(st[N].items()):
            c, ls, lw = style[s]
            counts[s] += 1
            ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=c, ls=ls, lw=lw, zorder=2,
                    solid_capstyle="round")
        ax.plot(xy[:, 0], xy[:, 1], ls="none", marker="o", ms=3.0, mfc="white", mec=INK, mew=0.6, zorder=3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(rf"$N={pow10(N)}$", fontsize=8, pad=2)
        ax.text(0.5, -0.03, f"found {counts['found']}, missed {counts['missed']}, spurious {counts['spurious']}",
                transform=ax.transAxes, ha="center", va="top", fontsize=7)
        if k == 0:
            panel_label(ax, "(a)", dx=4, dy=-4)
    hs = [Line2D([], [], color=style[s][0], ls=style[s][1], lw=style[s][2], label=s)
          for s in ("found", "missed", "spurious")]
    # Close under the graphs it explains, clear of the panel labels of the lower row.
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.516), ncol=3, handlelength=2.6,
               columnspacing=1.6)

    # The two error types use the same denominator, the true support size in that run.
    # This retains a meaningful comparison at low sample counts, including empty estimates.
    normalized = {}
    for r in rows:
        n_edges = r["edges_true_thr"]
        n_coeffs = r["total_thr"]
        missed_coeffs = r["coord_fn_pair_thr"] + r["coord_fn_site_thr"]
        spurious_coeffs = r["coord_fp_pair_thr"] + r["coord_fp_site_thr"]
        errors = (r["edges_missed_thr"] / n_edges, r["edges_spurious_thr"] / n_edges,
                  missed_coeffs / n_coeffs, spurious_coeffs / n_coeffs)
        normalized.setdefault((r["n"], r["N"]), []).append(np.array(errors) * 100)

    size_markers = {16: "o", 64: "s", 256: "^", 1024: "D"}
    for col, title in enumerate(("Interaction edges", "Coefficient support")):
        ax = fig.add_subplot(bot[0, col])
        for n in ns:
            for offset, color, linestyle, fill in [(0, missed_color, "-", missed_color),
                                                  (1, spurious_color, "--", "none")]:
                idx = 2 * col + offset
                replicates = [np.asarray(normalized[n, N])[:, idx] for N in Ns]
                y = [v.mean() for v in replicates]
                sem = [v.std(ddof=1) / np.sqrt(len(v)) for v in replicates]
                ax.errorbar(Na, y, yerr=sem, color=color, lw=LW,
                            marker=size_markers[n], ms=3.7, mfc=fill, mew=0.7,
                            ls=linestyle, elinewidth=0.7, capsize=0)
        ax.set_xscale("log")
        log_axis(ax, "x")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-0.24, 135)
        ax.set_yticks([0, 1, 10, 100])
        ax.set_yticklabels(["0", "1", "10", "100"])
        ax.set_title(title, fontsize=8, pad=4)
        ax.set_xlabel(r"channel uses $N$")
        if col == 0:
            ax.set_ylabel("errors per 100 true items")
            panel_label(ax, "(b)", dx=-32)

    size_keys = [Line2D([], [], ls="none", marker=size_markers[n], ms=3.7, color="#545454",
                        label=rf"$n={n}$") for n in ns]
    error_keys = [Line2D([], [], color=missed_color, ls="-", marker="o", ms=3.7, label="Missed"),
                  Line2D([], [], color=spurious_color, ls="--", marker="o", ms=3.7, mfc="none", label="Spurious")]
    fig.legend(handles=error_keys + size_keys, loc="lower center", bbox_to_anchor=(0.5, 0.008),
               ncol=6, fontsize=7.3, handlelength=1.7, columnspacing=1.05)

    save(fig, "fig_structure")


# --------------------------------------------------------------------------
# F3: components and constants
# --------------------------------------------------------------------------
DEG_COLORS = {1: "#84b9f3", 2: "#338ced", 3: "#0e3d7e"}
DEG_MARK = {1: "^", 2: "o", 3: "s"}


def fig_components():
    fig = plt.figure(figsize=(WIDTH, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.0], wspace=0.45,
                          left=0.08, right=0.985, bottom=0.17, top=0.91)
    T_design, b_rule = D.chosen_window("coef_grid", "coef_grid")
    b = D.allowance("coef_grid")
    assert abs(b_rule - b) < 1e-5, (T_design, b_rule, b)
    T_prov, _ = D.proven_window("coef_grid", 64)

    # (a) bias (top) and sd (bottom) against T
    sub = gs[0, 0].subgridspec(2, 1, hspace=0.12)
    axb = fig.add_subplot(sub[0])
    axs = fig.add_subplot(sub[1], sharex=axb)
    for d in (1, 2, 3):
        Ts, bias, sd = D.design_envelope("coef_grid", d)
        Ts = np.array(Ts)
        kw = dict(color=DEG_COLORS[d], marker=DEG_MARK[d], ms=2.6, lw=1.1, markevery=6)
        axb.plot(Ts, bias, **kw)
        axs.plot(Ts, sd, **kw)
        # Degrees two and three end less than a line of text apart: the lowest label hangs below its end.
        axb.text(Ts[-1] + 0.022, bias[-1], f"deg. {d}", fontsize=6.3, va="top" if d == 3 else "center")
        axs.text(Ts[-1] + 0.022, sd[-1], f"deg. {d}", fontsize=6.3, va="center")
    for ax in (axb, axs):
        ax.set_yscale("log")
        log_axis(ax, "y")
        ax.axvline(T_prov, color=GUIDE, lw=GUIDE_LW, ls="--", zorder=1)
        ax.axvline(T_design, color=GUIDE, lw=GUIDE_LW, ls="-", zorder=1)
    axb.plot([0, Ts[-1]], [b, b], color=GUIDE, lw=GUIDE_LW, ls=":", zorder=1)   # stops short of the labels
    axb.text(0.065, b * 1.3, r"$b$", fontsize=7, va="bottom")
    axb.text(T_prov + 0.012, 5e-1, "proven", fontsize=6.3, va="bottom", ha="right")
    axb.text(T_design - 0.012, 5e-1, "design", fontsize=6.3, va="bottom", ha="left")
    axb.set_ylim(1e-7, 4e-1)
    axs.set_ylim(2, 5e3)
    axb.set_xlim(0, 0.65)
    plt.setp(axb.get_xticklabels(), visible=False)
    axb.set_ylabel("bias", fontsize=7.5)
    axs.set_ylabel(r"sd $\times\sqrt{N}$", fontsize=7.5)
    axs.set_xlabel(r"window $T$")
    axs.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    panel_label(axb, "(a)", dx=-34)

    # (b) |standardized error| histograms against references
    ax = fig.add_subplot(gs[0, 1])
    ncg = D.sizes("coef_grid")[-1]
    zc = sorted({r["z"] for r in D.metrics("coef_grid") if r["n"] == ncg})[0]
    can = D.metrics("bias_canary")
    ncan = can[0]["n"]
    Ncan = max(r["N"] for r in can)
    zk = can[0]["z"]
    Ncg = max(r["N"] for r in D.metrics("coef_grid"))
    for camp, n, color, ls, lab in [("coef_grid", ncg, SIZE_COLORS[256], "-",
                                     rf"grid, $N={pow10(Ncg)}$"),
                                    ("bias_canary", ncan, C_OTHER, "-.",
                                     rf"canary, $N={pow10(Ncan)}$")]:
        lo, hi, cnt = D.pull_hist(camp, n)
        lo, hi, cnt = np.array(lo), np.array(hi), np.array(cnt, float)
        w = hi[0] - lo[0]
        dens = cnt / (cnt.sum() * w)
        last = np.nonzero(cnt)[0].max()
        e = np.append(lo[: last + 1], lo[last] + w)
        dd = np.where(dens[: last + 1] > 0, dens[: last + 1], np.nan)
        ax.stairs(dd, e, color=color, ls=ls, lw=1.1, label=lab, zorder=3, baseline=None)
    x = np.linspace(0, 8, 400)
    hn = 2 * np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    ry = 2 * x * np.exp(-x ** 2)
    ax.plot(x, hn, color=GUIDE, lw=GUIDE_LW, ls="-", zorder=1)
    ax.plot(x, ry, color=GUIDE, lw=GUIDE_LW, ls=":", zorder=1)
    ax.text(3.15, 2e-2, "half-normal", fontsize=6.3, rotation=-52)
    ax.text(3.6, 3e-6, "Rayleigh", fontsize=6.3, ha="right", va="center")
    ax.axvline(zc, color=GUIDE, lw=GUIDE_LW, ls="--")
    ax.axvline(zk, color=GUIDE, lw=GUIDE_LW, ls="--")
    ax.text(zk - 0.08, 0.8, rf"$z_{{{ncan}}}$", fontsize=6.5, ha="right", va="top")
    ax.text(zc + 0.08, 0.8, rf"$z_{{{ncg}}}$", fontsize=6.5, ha="left", va="top")
    ax.set_yscale("log")
    log_axis(ax, "y")
    ax.set_xlim(0, 7.5)
    ax.set_ylim(1e-8, 3)
    ax.set_xlabel(r"$|y_v-y_v^{\mathrm{true}}|/\mathrm{se}_v$")
    ax.set_ylabel("density")
    ax.legend(loc="lower left", handlelength=2.0, fontsize=6.2, borderaxespad=0.2)
    panel_label(ax, "(b)", dx=-34)

    # (c) wall-clock against n
    ax = fig.add_subplot(gs[0, 2])
    U = D.units("struct_rr3")
    ns = sorted({u["n"] for u in U})
    nsa = np.array(ns, float)
    smp = np.array([np.mean([u["seconds_sample"] for u in U if u["n"] == n]) for n in ns])
    lrn = np.array([np.mean([u["seconds_total"] - u["seconds_sample"] for u in U if u["n"] == n]) for n in ns])
    ax.plot(nsa, smp, color=C_THR, marker="o", ms=MS, lw=LW, label="sampling")
    ax.plot(nsa, lrn, color=C_OTHER, marker="^", ms=MS, lw=LW, ls="-.", label="learning")
    # The legend names the two curves; end labels repeated it and ran into the right edge.
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax, "y")
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(ns[0] / 1.5, ns[-1] * 1.6)
    ax.set_ylim(1e-1, 3e4)
    g2 = lrn[-1] * 2.5 * (nsa / nsa[-1]) ** 2
    g1 = smp[-1] * 0.3 * (nsa / nsa[-1])
    guide(ax, nsa, g2)
    guide(ax, nsa, g1)
    ax.text(nsa[1] * 0.9, g2[1] * 0.9 * 1.5, r"$\propto n^2$", fontsize=7, rotation_mode="anchor",
            rotation=screen_angle(ax, 1, 1, 10, 100), ha="left", va="bottom")
    ax.text(nsa[2] * 1.1, g1[2] * 1.1 / 1.5, r"$\propto n$", fontsize=7, rotation_mode="anchor",
            rotation=screen_angle(ax, 1, 1, 10, 10), ha="left", va="top")
    ax.set_xlabel(r"qubits $n$")
    ax.set_ylabel("wall-clock time (s)")
    ax.legend(loc="upper left", handlelength=2.0, borderaxespad=0.1)
    panel_label(ax, "(c)", dx=-34)
    save(fig, "fig_components")


# --------------------------------------------------------------------------
# F4: coefficient error before and after physical projection
# --------------------------------------------------------------------------
PHYSICAL_TABLE = "physical_scale.tsv"
C_RAW = INK                       # before projection: ink, dashed, open squares


def fig_physical():
    sc = D.read(PHYSICAL_TABLE)
    pns = sorted({r["n"] for r in sc})

    def stat(col):
        m, e = [], []
        for n in pns:
            v = np.array([r[col] for r in sc if r["n"] == n], dtype=float)
            m.append(v.mean())
            e.append(v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0)
        return np.array(m), np.array(e)

    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.22, top=0.97)
    nsa = np.array(pns, float)
    styles = [("raw", "before projection", C_RAW, "--", "s", "none"),
              ("projected", "after projection", C_THR, "-", "o", C_THR)]
    for key, label, col, ls, mk, mfc in styles:
        m, e = stat("loc1_phys_" + key)
        ax.errorbar(nsa, m, yerr=e, color=col, ls=ls, marker=mk, mfc=mfc, ms=MS, lw=LW, capsize=0,
                     label=label, zorder=3 if key == "projected" else 2)
    ax.set_xscale("log")
    ax.set_ylim(0.055, 0.125)
    ax.yaxis.set_major_locator(FixedLocator([0.06, 0.08, 0.10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"$E_{\mathrm{loc}}$")
    ax.legend(loc="upper left", handlelength=2.4, borderaxespad=0.1)
    ax.set_xlabel(r"qubits $n$")
    ax.xaxis.set_major_locator(FixedLocator(pns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in pns])
    ax.set_xlim(pns[0] / 1.35, pns[-1] * 1.25)
    save(fig, "fig_physical")


# --------------------------------------------------------------------------
# F5: approximately sparse models
# --------------------------------------------------------------------------
TAIL_N = 16
TAIL_SEL = [10 ** 7, 10 ** 8, 10 ** 9, 10 ** 10]
N_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # ordered sample counts: one hue, light to dark
C_ORACLE = GUIDE


def _tail_label(camp):
    p = D.TAIL_POWER[camp]
    return rf"$p={p:g}$, $R={D.tail_range(camp)}$"


def fig_tails():
    fig = plt.figure(figsize=(WIDTH, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.0], wspace=0.42,
                          left=0.075, right=0.975, bottom=0.15, top=0.93)
    camps = ["tails_a", "tails_b"]

    # (a) error in the lemma's norm against N at 16 sites, both powers
    sub = gs[0, 0].subgridspec(2, 1, hspace=0.12)
    axes = [fig.add_subplot(sub[0])]
    axes.append(fig.add_subplot(sub[1], sharex=axes[0]))
    for ax, camp in zip(axes, camps):
        S = D.summary(camp)
        Ns = [N for N in D.checkpoints(camp) if (TAIL_N, N) in S]
        Na = np.array(Ns, float)
        U = D.units_rows(camp)
        orc = np.array([np.mean([r["tail_oracle"] for (n, _), v in U.items() if n == TAIL_N
                                 for r in v if r["N"] == N]) for N in Ns])
        ax.plot(Na, orc, color=C_ORACLE, lw=1.0, ls="-", zorder=2)
        ax.plot(Na, [S[(TAIL_N, N)]["loc1_chi_naive_mean"] for N in Ns], color=C_NAIVE, marker="s",
                ms=MS - 1, mfc="white", mew=0.8, ls="--", lw=LW, zorder=3)
        ax.plot(Na, [S[(TAIL_N, N)]["loc1_chi_supp_mean"] for N in Ns], color=C_SUPP, marker="D",
                ms=MS - 1.3, ls="-.", lw=LW, zorder=3)
        ax.errorbar(Na, [S[(TAIL_N, N)]["loc1_chi_thr_mean"] for N in Ns],
                    yerr=[S[(TAIL_N, N)]["loc1_chi_thr_sem"] for N in Ns], color=C_THR, marker="o",
                    ms=MS - 1, ls="-", lw=LW, elinewidth=0.8, capsize=0, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_axis(ax)
        ax.set_ylim(2e-2, 2e5)
        ax.yaxis.set_major_locator(FixedLocator([1e-1, 1e1, 1e3, 1e5]))
        ax.text(0.04, 0.06, _tail_label(camp), transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom")
        ax.set_ylabel(r"$\|\hat\chi-\chi\|_{\mathrm{loc},1}$", fontsize=7.5)
    axes[0].set_xlim(5e4, 2e10)
    plt.setp(axes[0].get_xticklabels(), visible=False)
    axes[1].set_xlabel(r"channel uses $N$")
    hs = [Line2D([], [], color=C_THR, marker="o", ms=MS - 1, lw=LW, label="thresholded"),
          Line2D([], [], color=C_NAIVE, marker="s", ms=MS - 1, mfc="white", ls="--", lw=LW, label="naive"),
          Line2D([], [], color=C_SUPP, marker="D", ms=MS - 1.3, ls="-.", lw=LW, label="supp. support"),
          Line2D([], [], color=C_ORACLE, lw=1.0, label=r"$\min_\tau(r_\tau\nu+\beta_\tau)$")]
    axes[0].legend(handles=hs, loc="upper right", fontsize=5.8, handlelength=2.0, labelspacing=0.15,
                   borderaxespad=0.1)
    panel_label(axes[0], "(a)", dx=-30)

    # (b) kept fraction of the true pair coordinates by distance at four sample counts
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.12)
    axes = [fig.add_subplot(sub[0])]
    axes.append(fig.add_subplot(sub[1], sharex=axes[0]))
    for ax, camp in zip(axes, camps):
        for N, c in zip(TAIL_SEL, N_COLORS):
            kf = D.kept_by_distance(camp, TAIL_N, N)
            d = np.array(sorted(kf))
            ax.plot(d, [kf[x] for x in d], color=c, marker="o", ms=2.8, lw=1.1, zorder=3)
        ax.set_ylim(-0.06, 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("kept fraction", fontsize=7.5)
        ax.text(0.97, 0.94, _tail_label(camp), transform=ax.transAxes, fontsize=6.5, ha="right", va="top")
    axes[0].set_xlim(0.3, TAIL_N - 0.3)
    axes[0].set_xticks([1, 4, 8, 12, 15])
    plt.setp(axes[0].get_xticklabels(), visible=False)
    axes[1].set_xlabel(r"distance $r=|i-j|$")
    hs = [Line2D([], [], color=c, marker="o", ms=2.8, lw=1.1, label=rf"$N={pow10(N)}$")
          for N, c in zip(TAIL_SEL, N_COLORS)]
    axes[1].legend(handles=hs, loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=5.8,
                   handlelength=1.6, labelspacing=0.15, borderaxespad=0.1)
    panel_label(axes[0], "(b)", dx=-30)

    # (c) learned against true |J| at the largest N, coloured by distance, threshold marked
    ax = fig.add_subplot(gs[0, 2])
    camp = "tails_a"
    rows = [r for r in D.read(f"physical_{camp}.tsv") if r["n"] == TAIL_N and r["replicate"] == 1
            and r["class"] == "coupling"]
    last = D.units_rows(camp)[(TAIL_N, 1)][-1]
    nu_med = last["z"] * last["se_pair_median"] + last["b"]
    R = D.tail_range(camp)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("dist", N_COLORS)
    norm = matplotlib.colors.Normalize(vmin=1, vmax=R)
    lo, hi = 3e-3, 0.5
    floor = 4.5e-3
    t = np.array([abs(r["truth"]) for r in rows])
    e = np.array([abs(r["est_thresholded"]) for r in rows])
    d = np.array([r["j"] - r["i"] for r in rows])
    kept = e > 0
    band = 6.2e-3          # top of the "not kept" row; the identity starts above it
    ax.plot([band, hi], [band, hi], color=GUIDE, lw=GUIDE_LW, zorder=1)
    ax.axhline(nu_med, color=GUIDE, lw=GUIDE_LW, ls="--", zorder=1)
    ax.axhspan(lo, band, color=GUIDE, alpha=0.12, lw=0, zorder=0)
    ax.scatter(t[kept], e[kept], c=d[kept], cmap=cmap, norm=norm, s=7, linewidths=0, zorder=3)
    ax.scatter(t[~kept], np.full((~kept).sum(), floor), c=d[~kept], cmap=cmap, norm=norm, s=7,
               marker="v", linewidths=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.text(0.2, 0.2 / 1.9, "learned = true", fontsize=6.3, rotation=screen_angle(ax, lo, lo, hi, hi),
            rotation_mode="anchor", ha="center", va="top")
    ax.text(hi / 1.15, nu_med * 1.12, r"$\nu_v$ (median)", fontsize=6.3, ha="right", va="bottom")
    ax.text(hi / 1.15, floor, "not kept", fontsize=6.3, ha="right", va="center")
    ax.set_xlabel(r"true $|J_{ij}|$")
    ax.set_ylabel(r"learned $|J_{ij}|$")
    cax = ax.inset_axes([0.07, 0.62, 0.05, 0.33])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[1, 6, 12])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.4, length=1.6)
    cb.set_label(r"$r$", fontsize=6.5, labelpad=1)
    panel_label(ax, "(c)", dx=-32)
    save(fig, "fig_tails")


# --------------------------------------------------------------------------
# F6: rate, proven window and transfer
# --------------------------------------------------------------------------

def _transfer_window():
    """Window of the transfer campaign: its allowance is coef_grid's, so is its window (copied design)."""
    T, b = D.chosen_window("coef_grid", "coef_grid")
    assert abs(D.allowance("transfer") - b) < 1e-5
    return T


def fig_rates():
    fig = plt.figure(figsize=(WIDTH, 2.7))
    gs = fig.add_gridspec(1, 2, wspace=0.36, left=0.09, right=0.985, bottom=0.16, top=0.92)

    # (a) E_loc against N at degree three
    ax = fig.add_subplot(gs[0, 0])
    S = D.summary("rate_deg3")
    n = D.sizes("rate_deg3")[0]
    Ns = D.checkpoints("rate_deg3")
    Na = np.array(Ns, float)
    fit = D.rate_fit("rate_deg3")
    ax.errorbar(Na, [S[(n, N)]["loc1_phys_supp_mean"] for N in Ns], yerr=[S[(n, N)]["loc1_phys_supp_sem"] for N in Ns],
                color=C_SUPP, marker="D", ms=MS - 0.8, ls="-.", lw=LW, elinewidth=0.8, capsize=0, zorder=3,
                label="supplied support")
    ax.errorbar(Na, [S[(n, N)]["loc1_phys_thr_mean"] for N in Ns], yerr=[S[(n, N)]["loc1_phys_thr_sem"] for N in Ns],
                color=C_THR, marker="o", ms=MS, ls="-", lw=LW, elinewidth=0.8, capsize=0, zorder=4,
                label="thresholded")
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax)
    ax.set_xlim(5e4, 2e10)
    ax.set_ylim(1e-3, 30)
    xg = np.array([6e8, 1.5e10])      # right of the exact-support marker, so the label never crosses it
    yg = 0.4 * S[(n, Ns[-1])]["loc1_phys_supp_mean"] * np.sqrt(Ns[-1] / xg)
    guide(ax, xg, yg, ls="-")
    ax.text(7e8, 0.4 * S[(n, Ns[-1])]["loc1_phys_supp_mean"] * np.sqrt(Ns[-1] / 7e8) / 1.9,
            r"slope $-1/2$", fontsize=6.5, rotation=screen_angle(ax, 1e8, 1.0, 1e10, 0.1),
            rotation_mode="anchor", ha="left", va="top")
    fe = fit["first_exact"]
    ax.axvline(fe, color=GUIDE, lw=GUIDE_LW, ls=":", zorder=1)
    ax.text(fe * 1.3, 20, "exact support\nfrom here", fontsize=6.3, ha="left", va="top")
    ax.set_xlabel(r"channel uses $N$")
    ax.set_ylabel(r"$E_{\mathrm{loc}}$")
    ax.legend(loc="lower left", handlelength=2.0, borderaxespad=0.2, fontsize=6.3)
    panel_label(ax, "(a)", dx=-32)

    # (b) Two sampling windows on the same 64-qubit grid: recall (top) and E_loc (bottom).
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.12)
    axr = fig.add_subplot(sub[0])
    axe = fig.add_subplot(sub[1], sharex=axr)
    nn = 64
    for camp, T, col, mk, ls, z in [("coef_grid", 0.14, C_OTHER, "^", "-.", 3),
                                    ("proven_window", 0.03, C_THR, "o", "-", 4)]:
        Sx = D.summary(camp)
        Nx = sorted(N for n, N in Sx if n == nn)
        b = D.allowance(camp)
        lab = rf"$T={T:.2f}$, $b={b:.5f}$"
        axr.errorbar(Nx, [Sx[(nn, N)]["recall_thr_mean"] for N in Nx], yerr=[Sx[(nn, N)]["recall_thr_sem"] for N in Nx],
                     color=col, marker=mk, ms=MS - 0.8, ls=ls, lw=LW, elinewidth=0.8, capsize=0, zorder=z, label=lab)
        axe.errorbar(Nx, [Sx[(nn, N)]["loc1_phys_thr_mean"] for N in Nx],
                     yerr=[Sx[(nn, N)]["loc1_phys_thr_sem"] for N in Nx], color=col, marker=mk, ms=MS - 0.8,
                     ls=ls, lw=LW, elinewidth=0.8, capsize=0, zorder=z)
    axr.set_xscale("log")
    log_axis(axr, "x")
    axe.set_yscale("log")
    log_axis(axe, "y")
    axr.set_xlim(5e4, 6e9)
    axr.set_ylim(-0.06, 1.1)
    axr.set_yticks([0, 0.5, 1])
    axe.set_ylim(2e-2, 20)
    plt.setp(axr.get_xticklabels(), visible=False)
    axr.set_ylabel("fraction of nonzero\ncoefficients detected", fontsize=7.5, linespacing=1.05)
    axe.set_ylabel(r"$E_{\mathrm{loc}}$", fontsize=7.5)
    axe.set_xlabel(r"channel uses $N$")
    axr.legend(loc="upper left", handlelength=2.0, borderaxespad=0.1, fontsize=6.0, labelspacing=0.2)
    panel_label(axr, "(b)", dx=-32)

    save(fig, "fig_rates")


def fig_transfer():
    """Grid design applied to cubic graphs: coefficient errors and support decisions."""
    fig, (axs, axf) = plt.subplots(2, 1, sharex=True, figsize=(3.5, 3.6))
    fig.subplots_adjust(hspace=0.23, left=0.18, right=0.96, bottom=0.14, top=0.98)
    Sx = D.summary("transfer")
    nn = D.sizes("transfer")[0]
    Nx = D.checkpoints("transfer")
    b = D.allowance("transfer")
    T = _transfer_window()
    Ts, bias, _ = D.design_envelope("struct_rr3", 2)
    bias_t = bias[[round(t, 6) for t in Ts].index(round(T, 6))]
    axs.errorbar(Nx, [Sx[(nn, N)]["support_max_abs_error_mean"] for N in Nx],
                 yerr=[Sx[(nn, N)]["support_max_abs_error_sem"] for N in Nx], color=C_THR, marker="o", ms=MS - 0.8,
                 ls="-", lw=LW, elinewidth=0.8, capsize=0, zorder=4)
    axs.axhline(bias_t, color=GUIDE, lw=GUIDE_LW, ls="--", zorder=1)
    axs.axhline(b, color=GUIDE, lw=GUIDE_LW, ls=":", zorder=1)
    axs.text(7e4, bias_t * 1.15, "exact bias", fontsize=6.3, ha="left", va="bottom")
    axs.text(7e4, b / 1.15, r"allowance $b$", fontsize=6.3, ha="left", va="top")
    axs.set_xscale("log")
    axs.set_yscale("log")
    log_axis(axs)
    axs.set_xlim(5e4, 2e9)
    axs.set_ylim(2e-3, 3)
    plt.setp(axs.get_xticklabels(), visible=False)
    axs.set_ylabel("largest error\non support", fontsize=7.5)
    transfer = D.metrics("transfer")
    kinds = [
        ("missed", "coord_fn_site_thr", "coord_fn_pair_thr", C_MISSED, "o", "-"),
        ("spurious", "coord_fp_site_thr", "coord_fp_pair_thr", C_THR, "s", "--"),
    ]
    for label, site, pair, color, marker, line in kinds:
        counts = np.array([[r[site] + r[pair] for r in transfer if r["N"] == N] for N in Nx])
        means = counts.mean(axis=1)
        errors = counts.std(axis=1, ddof=1) / np.sqrt(counts.shape[1])
        axf.errorbar(Nx, means, yerr=errors, color=color, marker=marker, ls=line,
                     mfc=color if label == "missed" else "none", ms=MS - 1.1,
                     elinewidth=0.8, capsize=0, label=label)
    axf.set_yscale("symlog", linthresh=1)
    axf.set_yticks([0, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"])
    axf.set_ylim(-0.25, 1500)
    axf.set_ylabel("coefficient errors\nper run", fontsize=7.5)
    axf.legend(loc="upper right", fontsize=6.0, handlelength=1.5, labelspacing=0.15, borderaxespad=0.1)
    axf.set_xlabel(r"channel uses $N$")
    save(fig, "fig_transfer")


def main():
    manifest = {"generator": "scripts/numerics_figures.py", "data_dir": "reproducibility/data/numerics",
                "figures": {}}
    for name, fn in [("fig_coefficients", fig_coefficients), ("fig_structure", fig_structure),
                     ("fig_components", fig_components), ("fig_physical", fig_physical),
                     ("fig_tails", fig_tails), ("fig_rates", fig_rates), ("fig_transfer", fig_transfer)]:
        if name == "fig_physical" and not os.path.exists(D.path(PHYSICAL_TABLE)):
            continue                  # optional figure: physical_scale tables absent
        D.TABLES_READ.clear()
        fn()
        manifest["figures"][name] = {
            "pdf": f"figures/numerics/{name}.pdf",
            "png": f"figures/numerics/{name}.png",
            "inputs": [{"table": t, "sha256": D.sha256(t)} for t in sorted(D.TABLES_READ)],
        }
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
