"""Fungsi visualisasi (matplotlib) untuk dashboard dan laporan."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

C1, C2, C3 = "#1f4e79", "#c0392b", "#2e8b57"


def fig_circuit(I, R=(2, 2, 2, 2)):
    """Skema rangkaian 4 simpul / 4 resistor (sesuai gambar soal) dengan arus hasil SPL."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    P = {"V1": (0, 3), "V2": (4, 3), "V3": (0, 0), "V4": (4, 0)}
    segs = [("V1", "V2", "R1"), ("V1", "V3", "R2"), ("V2", "V4", "R3"), ("V3", "V4", "R4")]
    for k, (a, b, name) in enumerate(segs):
        (x1, y1), (x2, y2) = P[a], P[b]
        ax.plot([x1, x2], [y1, y2], color="k", lw=2, zorder=1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (0.9, 0.35) if y1 == y2 else (0.35, 0.9)
        ax.add_patch(plt.Rectangle((mx - w / 2, my - h / 2), w, h, fc="white", ec=C1, lw=2, zorder=2))
        off = (0, 0.55) if y1 == y2 else (-0.55 if x1 == 0 else 0.55, 0)
        ha = "center" if y1 == y2 else ("right" if x1 == 0 else "left")
        ax.text(mx + off[0], my + off[1], f"{name} = {R[k]} Ω\nI{k+1} = {float(I[k]):.3g} A",
                ha=ha, va="center", fontsize=9, color=C1)
    for name, (x, y) in P.items():
        ax.scatter([x], [y], s=120, color="k", zorder=3)
        ax.text(x + (-0.3 if x == 0 else 0.3), y + (0.3 if y else -0.3), name, ha="center", fontsize=11, weight="bold")
    ax.set_xlim(-2.2, 6.2); ax.set_ylim(-1, 4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Rangkaian resistor dan arus hasil SPL", fontsize=10)
    fig.tight_layout()
    return fig


def fig_solution_family(x_p, v, lo=0.0, hi=2.0, idx_free=3, t_star=None):
    """Keluarga solusi x(t)=x_p+t v. Menampilkan I_j(t) dan rentang t yang masuk akal (arus >= 0)."""
    t = np.linspace(lo - 1, hi + 1, 200)
    X = np.array(x_p, float)[:, None] + np.array(v, float)[:, None] * t
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for j in range(X.shape[0]):
        ax.plot(t, X[j], lw=2, label=f"$I_{j+1}(t)$")
    ax.axvspan(lo, hi, color=C3, alpha=0.12, label=f"rentang wajar {lo:g}≤t≤{hi:g}")
    ax.axhline(0, color="gray", lw=.8)
    if t_star is not None:
        ax.axvline(t_star, color=C2, ls="--", label=f"norma minimum (t={t_star:g})")
    ax.set_xlabel("parameter t  ($I_4=t$)"); ax.set_ylabel("arus (A)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3)
    ax.set_title("Keluarga solusi umum", fontsize=10)
    fig.tight_layout()
    return fig


def fig_norm_curve(x_p, v, t_star):
    t = np.linspace(-1, 4, 200)
    X = np.array(x_p, float)[:, None] + np.array(v, float)[:, None] * t
    nrm = np.linalg.norm(X, axis=0)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(t, nrm, color=C1, lw=2)
    xs = np.array(x_p, float) + np.array(v, float) * t_star
    ax.scatter([t_star], [np.linalg.norm(xs)], color=C2, zorder=3, label=f"minimum: ‖x‖={np.linalg.norm(xs):.4g}")
    ax.set_xlabel("t"); ax.set_ylabel("‖x(t)‖"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Norma solusi terhadap parameter t", fontsize=10)
    fig.tight_layout()
    return fig


def fig_residual(b_inc, Ax):
    b_inc = np.array(b_inc, float).ravel(); Ax = np.array(Ax, float).ravel()
    k = np.arange(1, len(b_inc) + 1); w = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.bar(k - w / 2, b_inc, w, label="b (data)", color=C1)
    ax.bar(k + w / 2, Ax, w, label="A x̂ (hasil model)", color=C3)
    for i in range(len(k)):
        r = b_inc[i] - Ax[i]
        if abs(r) > 1e-9:
            ax.annotate(f"r={r:+.3g}", (k[i], max(b_inc[i], Ax[i]) + .1), ha="center", color=C2, fontsize=9)
    ax.set_xticks(k); ax.set_xlabel("persamaan ke-i"); ax.legend(); ax.grid(alpha=.3, axis="y")
    ax.set_title("Kuadrat terkecil: data vs hasil dan residual", fontsize=10)
    fig.tight_layout()
    return fig


def fig_eigen(A, eig_pairs):
    w = [float(e[0]) for e in eig_pairs]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.stem(range(1, len(w) + 1), sorted(w, reverse=True), basefmt=" ")
    ax.set_xlabel("urutan"); ax.set_ylabel("λ"); ax.grid(alpha=.3)
    ax.set_title("Nilai eigen A", fontsize=10)
    fig.tight_layout()
    return fig


def fig_transform_square(A2):
    """Citra persegi satuan dan vektor eigen di bidang (x1,x2) oleh blok kiri-atas 2x2."""
    A2 = np.array(A2, float)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    img = sq @ A2.T
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.add_patch(Polygon(sq, closed=True, fc=C1, alpha=.25, ec=C1, label="persegi satuan"))
    ax.add_patch(Polygon(img, closed=True, fc=C2, alpha=.25, ec=C2, label="citra  T(x)=Ax"))
    w, V = np.linalg.eig(A2)
    for lam, v in zip(w, V.T):
        v = np.real(v); v = v / np.linalg.norm(v)
        ax.annotate("", xy=v * 3, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=C3))
        ax.text(*(v * 3.1), f"λ={np.real(lam):.3g}", color=C3, fontsize=9)
    lim = max(3.5, np.abs(img).max() + 1)
    ax.set_xlim(-0.5, lim); ax.set_ylim(-0.5, lim); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Transformasi linear pada bidang $(x_1,x_2)$", fontsize=10)
    fig.tight_layout()
    return fig


def fig_svd(s):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.bar(range(1, len(s) + 1), s, color=C1)
    for i, v in enumerate(s):
        ax.text(i + 1, v + .1, f"{v:.3g}", ha="center", fontsize=9)
    ax.set_xticks(range(1, len(s) + 1)); ax.set_xlabel("i"); ax.set_ylabel("σᵢ"); ax.grid(alpha=.3, axis="y")
    ax.set_title("Nilai singular A", fontsize=10)
    fig.tight_layout()
    return fig


def fig_sparsity(A, L=None, U=None):
    A = np.array(A, float)
    mats = [("A", A)] + ([("L", np.array(L, float)), ("U", np.array(U, float))] if L is not None else [])
    fig, axs = plt.subplots(1, len(mats), figsize=(2.6 * len(mats), 2.8))
    axs = np.atleast_1d(axs)
    for ax, (nm, M) in zip(axs, mats):
        ax.spy(M, markersize=14, color=C1)
        ax.set_title(f"{nm}: nnz={np.count_nonzero(M)}/{M.size}", fontsize=9)
    fig.suptitle("Pola sparsitas", fontsize=10)
    fig.tight_layout()
    return fig
