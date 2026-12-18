"""Restyled copy for Poster/versions/attractive-v2 (sans labels, thicker lines, two noise levels).

Simulation figures for the poster.

Produces, at true print size (so Typst includes them without scaling):

    Poster/figures/sim/signal_qubit.pdf    26.6 x 15.5 cm  "Qubits: expected signal"
    Poster/figures/sim/cluster_qubit.pdf   22.85 x 9.8 cm  clustering, qubit (d=2)
    Poster/figures/sim/cluster_qutrit.pdf  22.85 x 9.8 cm  clustering, qutrit (d=3)

Fonts match the poster body (Libertinus Serif + Libertinus Math) via the PGF
backend and pdflatex.  Colours follow the poster theme (swiss).

The clustering figures are drawn from the datasets saved by
Code/mlqs_compatibility.ipynb (no re-simulation):
    Plots&Data/MLQS/clustered_noisy_dataset_[11.25_3clusters_numerical].pkl
    Plots&Data/MLQS/3dims/clustered_noisy_dataset_[11.25_4clusters_numerical].pkl

Run from Code/:  python scripts/poster_figures.py
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, HERE)
try:
    from compatibility_tools import CompatibilityMeasure  # noqa: E402
    from qutip import Qobj, sigmax, sigmay, sigmaz  # noqa: E402
except ImportError:
    if "--export" not in sys.argv:   # the export step alone runs without qutip
        raise

OUT = os.path.join(ROOT, "Poster", "versions", "attractive-v2", "figures", "sim")
DATA_QUBIT = os.path.join(CODE, "Plots&Data", "MLQS", "clustered_noisy_dataset_[11.25_3clusters_numerical].pkl")
DATA_QUTRIT = os.path.join(CODE, "Plots&Data", "MLQS", "3dims", "clustered_noisy_dataset_[11.25_4clusters_numerical].pkl")

# ---------------------------------------------------------------- assumptions
# Expected-signal figure.  These are PLACEHOLDER experimental numbers: confirm
# before the poster goes to print.
N_PER_SETTING = 5000      # heralded photons detected per (A, B) setting
VISIBILITY = 0.95         # interference visibility of the switch at the NPBS
THETAS_DEG = np.arange(0, 181, 15)
SEED = 2026

# Box sizes in poster.qmd (cm). Content width 78.1 cm, gutter 2.2 cm:
#   row "Setup | Qubits" widths 1.85fr,1fr -> (78.1-2.2)/2.85 = 26.63 cm
SIGNAL_W, SIGNAL_H = 22.32, 17.6   # row 3 widths 2.4fr,1fr -> (78.1-2.2)/3.4

# ---------------------------------------------------------------- style
CM = 1 / 2.54
INK, MUTED, RULE = "#111111", "#555555", "#9AA3AF"
ACCENT, SECOND = "#D22B26", "#1F4A8A"
SPHERE_FILL = "#EEF1F5"
# categorical, validated (dataviz validate_palette.js, light, white surface)
CAT = ["#2A5CAA", "#D22B26", "#C98500", "#0E8F86"]

FS = 30     # labels (poster body text is 30 pt)
FS_TICK = 28

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": "\n".join([
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath}",
        r"\usepackage{libertinus-type1}",
        r"\usepackage{libertinust1math}",
        r"\usepackage{braket}",
        r"\usepackage{tgheros}",
        r"\renewcommand{\familydefault}{\sfdefault}",
    ]),
    "text.usetex": True,
    "font.family": "sans-serif",
    "font.size": FS,
    "axes.labelsize": FS,
    "axes.titlesize": FS,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 1.8,
    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,
    "xtick.major.size": 9,
    "ytick.major.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=600)   # dpi only affects rasterized artists (matrices)
    plt.close(fig)
    print("wrote", path)


# ============================================================ 1. qubit signal
def projectors_from_bloch(theta):
    """Eigenprojectors of n.sigma with n at Bloch angle theta from z (x-z plane)."""
    n = (np.sin(theta), 0.0, np.cos(theta))
    ns = n[0] * sigmax() + n[2] * sigmaz()
    from qutip import qeye
    return [(qeye(2) + ns) / 2, (qeye(2) - ns) / 2]


def fig_signal_qubit():
    cm = CompatibilityMeasure(method="analytical")
    PZ = projectors_from_bloch(0.0)

    th_fine = np.linspace(0, np.pi, 400)
    ideal = 0.25 * np.sin(th_fine) ** 2

    th = np.deg2rad(THETAS_DEG)
    # p_- from the MED computed by the same code used for clustering: p_- = MED^2 / 2
    p_ideal = np.array([cm.mutual_eigenspace_disturbance(PZ, projectors_from_bloch(t)) ** 2 / 2 for t in th])
    assert np.allclose(p_ideal, 0.25 * np.sin(th) ** 2, atol=1e-9)

    # finite visibility: p_- -> (1 - V)/2 + V p_-
    p_true = (1 - VISIBILITY) / 2 + VISIBILITY * p_ideal
    rng = np.random.default_rng(SEED)
    k = rng.binomial(N_PER_SETTING, p_true)
    p_hat = k / N_PER_SETTING
    sig = np.sqrt(p_hat * (1 - p_hat) / N_PER_SETTING)

    fig = plt.figure(figsize=(SIGNAL_W * CM, SIGNAL_H * CM))
    ax = fig.add_axes([0.17, 0.175, 0.80, 0.52])
    h_ideal, = ax.plot(np.rad2deg(th_fine), ideal, color=INK, lw=3.6, zorder=2)
    h_vis, = ax.plot(np.rad2deg(th_fine), (1 - VISIBILITY) / 2 + VISIBILITY * ideal,
                     color=MUTED, lw=3.0, ls=(0, (5, 4)), zorder=2)
    h_sim = ax.errorbar(THETAS_DEG, p_hat, yerr=sig, fmt="o", ms=15, mfc=ACCENT, mec="white", mew=2.0,
                        ecolor=ACCENT, elinewidth=3.0, capsize=7, capthick=3.0, zorder=3)

    fig.legend([h_ideal, h_sim, h_vis],
               [r"ideal: $p_- = \tfrac14\sin^2\theta$",
                rf"simulated, ${N_PER_SETTING}$ photons per point",
                rf"visibility $V={VISIBILITY:.2f}$"],
               loc="upper left", bbox_to_anchor=(0.02, 1.0), ncol=1, frameon=False,
               handlelength=2.2, handletextpad=0.6, labelspacing=0.6, borderaxespad=0.2)

    ax.set_xlim(-6, 186)
    ax.set_ylim(0, 0.275)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xticklabels([r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", r"$180^\circ$"])
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_yticklabels(["0", "0.05", "0.10", "0.15", "0.20", "0.25"])
    ax.set_xlabel(r"Angle $\theta$ between eigenbases of $A$, $B$")
    ax.set_ylabel(r"$p_-$")
    ax.grid(axis="y", color="#DDDDDD", lw=1.2)
    ax.set_axisbelow(True)
    save(fig, "signal_qubit.pdf")
    return dict(theta=THETAS_DEG, p_hat=p_hat, sigma=sig)


# ============================================================ helpers
def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def block_truth(n, k):
    return np.repeat(np.arange(k), n // k)


def align_labels(labels, truth, k):
    """Map arbitrary k-medoids label ids onto ground-truth block ids (majority vote)."""
    mapping = {}
    for c in range(k):
        vals, cnt = np.unique(labels[truth == c], return_counts=True)
        mapping[vals[np.argmax(cnt)]] = c
    # any label not chosen by a block keeps a free id
    free = [c for c in range(k) if c not in mapping.values()]
    for v in np.unique(labels):
        if v not in mapping:
            mapping[v] = free.pop(0)
    return np.array([mapping[v] for v in labels])


# ============================================================ 2. qubit clustering
ELEV, AZIM = np.deg2rad(18), np.deg2rad(-58)


def project(r):
    """Orthographic view: returns screen (u, v) and depth w (>0 towards viewer)."""
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    u = -x * np.sin(AZIM) + y * np.cos(AZIM)
    v = z * np.cos(ELEV) - (x * np.cos(AZIM) + y * np.sin(AZIM)) * np.sin(ELEV)
    w = (x * np.cos(AZIM) + y * np.sin(AZIM)) * np.cos(ELEV) + z * np.sin(ELEV)
    return u, v, w


def great_circle(ax, normal_axis, lw, color):
    t = np.linspace(0, 2 * np.pi, 361)
    if normal_axis == "z":
        pts = np.stack([np.cos(t), np.sin(t), 0 * t], -1)
    elif normal_axis == "y":
        pts = np.stack([np.cos(t), 0 * t, np.sin(t)], -1)
    else:
        pts = np.stack([0 * t, np.cos(t), np.sin(t)], -1)
    u, v, w = project(pts)
    front = w >= 0
    for mask, ls in ((~front, (0, (3, 3))), (front, "-")):
        uu, vv = np.where(mask, u, np.nan), np.where(mask, v, np.nan)
        ax.plot(uu, vv, color=color, lw=lw, ls=ls, zorder=1 if ls != "-" else 4)


def draw_bloch(ax, vecs, colors, wrong=None):
    ax.add_patch(Circle((0, 0), 1, facecolor=SPHERE_FILL, edgecolor="none", zorder=0))
    great_circle(ax, "z", 1.6, RULE)
    great_circle(ax, "y", 1.2, "#C3C9D1")
    # axes
    for e, lab in ((np.array([1.0, 0, 0]), "x"), (np.array([0, 1.0, 0]), "y"), (np.array([0, 0, 1.0]), "z")):
        u, v, _ = project(np.stack([-e, e]))
        ax.plot(u, v, color="#C3C9D1", lw=0.8, zorder=1)
        ul, vl, _ = project(1.14 * e)
        ax.text(ul, vl, rf"${lab}$", color=MUTED, fontsize=FS_TICK - 2, ha="center", va="center", zorder=6)
    tips_u, tips_v, depth = project(vecs)
    order = np.argsort(depth)
    for i in order:
        a = 0.85 if depth[i] >= 0 else 0.45
        ax.plot([0, tips_u[i]], [0, tips_v[i]], color=colors[i], lw=1.6, alpha=a, zorder=2 if depth[i] < 0 else 3,
                solid_capstyle="round")
    ax.scatter(tips_u, tips_v, s=16, c=colors, lw=0, zorder=3)
    if wrong is not None:
        ax.scatter(tips_u[wrong], tips_v[wrong], s=150, facecolor="none", edgecolor=INK, lw=2.4, zorder=7)
    ax.add_patch(Circle((0, 0), 1, facecolor="none", edgecolor=RULE, lw=2.2, zorder=5))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def bloch_vec(E):
    E = Qobj(E)
    return np.array([(E * s).tr().real for s in (sigmax(), sigmay(), sigmaz())])


# Side-by-side layout: each clustering figure fills one half of the clustering card
# (twocol inside 2.4fr of row 4): 26.29 x 12.8 cm.
CLUSTER_W, CLUSTER_H = 26.29, 12.65
# shared vertical layout (cm from the bottom): panels start at Y_PANEL,
# eta and the score sit below them, the same rows in both figures
Y_PANEL, Y_ETA, Y_SCORE = 2.75, 2.0, 1.05


def _ax_cm(fig, x, y, w, h):
    """Add axes positioned in cm from the lower-left corner of the figure."""
    W, H = fig.get_size_inches() / CM
    return fig.add_axes([x / W, y / H, w / W, h / H])


def _txt_cm(fig, x, y, text, **kw):
    W, H = fig.get_size_inches() / CM
    return fig.text(x / W, y / H, text, **kw)


def _header(fig, text):
    """Panel header naming the dimension, in the poster's heading font."""
    _txt_cm(fig, 0.05, CLUSTER_H - 0.6, r"\sffamily\bfseries " + text, ha="left", va="center", fontsize=FS - 2)


def fig_cluster_qubit():
    ds = load(DATA_QUBIT)
    etas = sorted(ds["per_eta"])
    k = len(ds["meta"]["mubs_array"])
    basis_names = [r"$Z$", r"$X$", r"$Y$"]   # mubs_array [1,1,1] for d=2: Z, X, XZ ~ Y

    fig = plt.figure(figsize=(CLUSTER_W * CM, CLUSTER_H * CM))
    _header(fig, r"Qubits ($d=2$)")
    S = 8.4                                   # sphere box (cm)
    pitch = CLUSTER_W / 3
    y_sph = Y_PANEL
    stats = {}
    for j, eta in enumerate(etas):
        blob = ds["per_eta"][eta]
        lab = np.asarray(blob["labels"]["kmedoids"])
        n = len(lab)
        truth = block_truth(n, k)
        lab = align_labels(lab, truth, k)
        wrong_obs = np.where(lab != truth)[0]
        vecs, cols, wrong_idx = [], [], []
        for i, E_list in enumerate(blob["noisy_E"]):
            for E in E_list:
                if i in wrong_obs:
                    wrong_idx.append(len(vecs))
                vecs.append(bloch_vec(E))
                cols.append(CAT[lab[i]])
        xc = (j + 0.5) * pitch
        ax = _ax_cm(fig, xc - S / 2, y_sph, S, S)
        draw_bloch(ax, np.array(vecs), cols, wrong=wrong_idx or None)
        correct = int((lab == truth).sum())
        stats[eta] = (correct, n)
        _txt_cm(fig, xc, Y_ETA, rf"$\eta={eta:.2f}$", ha="center", va="center", fontsize=FS)
        _txt_cm(fig, xc, Y_SCORE, rf"{correct}/{n} correct", ha="center", va="center",
                fontsize=FS_TICK - 3, color=MUTED)

    # legend in the header row, right of "Qubits (d=2)"; "k-medoids:" is an entry without a mark
    handles = [Line2D([], [], ls="", label="k-medoids:")]
    handles += [Line2D([0], [0], color=CAT[c], lw=4, label=basis_names[c]) for c in range(k)]
    handles.append(Line2D([0], [0], marker="o", ls="", mfc="none", mec=INK, mew=1.8, ms=13, label="misassigned"))
    fig.legend(handles=handles, loc="center right", ncol=len(handles), frameon=False,
               bbox_to_anchor=(1.0, (CLUSTER_H - 0.6) / CLUSTER_H), borderaxespad=0.1,
               handlelength=1.1, columnspacing=0.8, handletextpad=0.35,
               fontsize=FS_TICK - 3)
    save(fig, "cluster_qubit.pdf")
    return stats


# ============================================================ 3. qutrit clustering
def fig_cluster_qutrit():
    ds = load(DATA_QUTRIT)
    etas = sorted(ds["per_eta"])
    k = len(ds["meta"]["mubs_array"])
    names = [r"$Z$", r"$X$", r"$XZ$", r"$XZ^2$"]
    vmax = np.sqrt(2 / 3)   # MED between two qutrit MUBs (projective, rho = 1/3)

    fig = plt.figure(figsize=(CLUSTER_W * CM, CLUSTER_H * CM))
    _header(fig, r"Qutrits ($d=3$)")
    _txt_cm(fig, CLUSTER_W - 0.1, CLUSTER_H - 0.6, r"$\eta$: maximum noise strength",
            ha="right", va="center", fontsize=FS_TICK - 2, color=MUTED)
    sq, gap, x_first = 7.0, 0.45, 2.1          # matrix side, gap, left offset (cm)
    strip_gap, strip_h = 0.12, 0.42
    y0 = Y_PANEL                              # bottom of the matrices
    y_top = y0 + sq + strip_gap + strip_h     # top of the k-medoids strip
    stats = {}
    for j, eta in enumerate(etas):
        blob = ds["per_eta"][eta]
        D = np.asarray(blob["D"])
        lab = np.asarray(blob["labels"]["kmedoids"])
        n = len(lab)
        truth = block_truth(n, k)
        lab = align_labels(lab, truth, k)
        stats[eta] = (int((lab == truth).sum()), n)
        x0 = x_first + j * (sq + gap)
        ax = _ax_cm(fig, x0, y0, sq, sq)
        im = ax.imshow(D, cmap="Greys", vmin=0, vmax=vmax, interpolation="nearest", origin="upper",
                       extent=(0, n, n, 0), rasterized=True)
        m = n // k
        for b in range(1, k):
            ax.axhline(b * m, color="white", lw=1.0)
            ax.axvline(b * m, color="white", lw=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        # k-medoids assignment strip above the matrix
        sax = _ax_cm(fig, x0, y_top - strip_h, sq, strip_h)
        sax.imshow(lab[None, :], aspect="auto", interpolation="nearest",
                   cmap=matplotlib.colors.ListedColormap(CAT[:k]), vmin=-0.5, vmax=k - 0.5, rasterized=True)
        sax.axis("off")
        _txt_cm(fig, x0 + sq / 2, Y_ETA, rf"$\eta={eta:.2f}$", ha="center", va="center", fontsize=FS)
        _txt_cm(fig, x0 + sq / 2, Y_SCORE, rf"{stats[eta][0]}/{n} correct", ha="center", va="center",
                fontsize=FS_TICK - 3, color=MUTED)
        if j == 0:
            # row labels = true basis, with a colour key; the top bar is the k-medoids assignment
            for c in range(k):
                ax.add_patch(Rectangle((-14, c * m + 4), 9, m - 8, color=CAT[c], clip_on=False))
                ax.text(-20, (c + 0.5) * m, names[c], ha="right", va="center", fontsize=FS_TICK - 1, color=INK)
            _txt_cm(fig, x0, y_top + 0.45, "k-medoids assignment", ha="left", va="center",
                    fontsize=FS_TICK - 3, color=MUTED)

    cax = _ax_cm(fig, x_first + 3 * sq + 2 * gap + 0.35, y0, 0.35, sq)
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.4, 0.8])
    cb.ax.set_yticklabels(["0", "0.4", "0.8"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=FS_TICK - 3, length=4)
    cb.ax.set_title(r"$\mathrm{MED}_\rho$", fontsize=FS_TICK - 2, pad=16, loc="left")
    save(fig, "cluster_qutrit.pdf")
    return stats


def export_svg_png(names=("signal_qubit", "cluster_qubit", "cluster_qutrit")):
    """Quarto's bundled Typst cannot embed PDF images -> also write SVG (text as paths) + 300 dpi PNG.

    Needs PyMuPDF (installed in the p-qlif env, not in mlqs).  Can be run separately:
        p-qlif/python.exe scripts/poster_figures.py --export
    """
    try:
        import pymupdf
    except ImportError:
        print("PyMuPDF missing: run  p-qlif/python.exe scripts/poster_figures.py --export  for SVG/PNG")
        return
    for n in names:
        page = pymupdf.open(os.path.join(OUT, n + ".pdf"))[0]
        with open(os.path.join(OUT, n + ".svg"), "w", encoding="utf8") as f:
            f.write(page.get_svg_image(text_as_path=True))
        page.get_pixmap(dpi=600).save(os.path.join(OUT, n + ".png"))
        print("wrote", n + ".svg/.png")


if __name__ == "__main__" and "--export" in sys.argv:
    export_svg_png()
elif __name__ == "__main__":
    s1 = fig_signal_qubit()
    print("signal:", {int(t): (round(p, 4), round(e, 4)) for t, p, e in zip(s1["theta"], s1["p_hat"], s1["sigma"])})
    print("qubit clustering:", fig_cluster_qubit())
    print("qutrit clustering:", fig_cluster_qutrit())
