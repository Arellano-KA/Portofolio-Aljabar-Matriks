"""Modul perhitungan portofolio Aljabar Matriks (tanpa dependensi Streamlit).

Semua perhitungan inti memakai sympy (eksak / rasional) sehingga hasilnya dapat
dibandingkan langkah demi langkah dengan perhitungan manual (tulis tangan).
NumPy dipakai sebagai pemeriksa numerik, bukan pengganti langkah manual.
"""
import numpy as np
import sympy as sp

# ------------------------------------------------------------------ data soal
A_DEFAULT = [[2, 2, 0, 0], [2, 5, 0, 0], [0, 0, 2, 2], [0, 0, 2, 2]]
B_DEFAULT = [4, 7, 4, 4]
B_INCONSISTENT_DEFAULT = [4, 7, 4, 6]   # satu data diubah (b4: 4 -> 6) untuk Tugas 4


def to_sym(M):
    """Ubah list/ndarray angka menjadi sympy Matrix rasional."""
    arr = np.array(M, dtype=object)
    f = np.vectorize(lambda v: sp.nsimplify(v, rational=True), otypes=[object])
    return sp.Matrix(f(arr).tolist())


def vec_norm(v):
    return sp.sqrt((v.T * v)[0, 0])


def _fmt(x):
    return sp.nsimplify(x)


def analyze(A_in, b_in, b_inc_in):
    """Menghitung seluruh keluaran Tugas 1-7. Mengembalikan dict."""
    A = to_sym(A_in)
    b = to_sym(b_in)
    b_inc = to_sym(b_inc_in)
    m, n = A.shape
    out = {"A": A, "b": b, "b_inc": b_inc, "m": m, "n": n}

    # ---------------------------------------------------------- Tugas 1
    rref_A, piv = A.rref()
    ns = A.nullspace()                       # relasi antar-kolom: A c = 0
    out["rref_A"], out["pivots"] = rref_A, list(piv)
    out["rank"] = A.rank()
    out["col_basis"] = A.columnspace()
    out["row_basis"] = A.rowspace()
    out["null_basis"] = ns
    out["nullity"] = len(ns)
    out["independent"] = (len(ns) == 0)
    # relasi kolom: tiap vektor null memberi  sum_j c_j * kolom_j = 0
    rel = []
    for v in ns:
        terms = [f"({sp.nsimplify(v[j])})·k{j+1}" for j in range(n) if v[j] != 0]
        rel.append(" + ".join(terms) + " = 0")
    out["col_relations"] = rel

    # ---------------------------------------------------------- Tugas 2
    Ab = A.row_join(b)
    out["Ab"] = Ab
    out["rref_Ab"], _ = Ab.rref()
    out["rank_Ab"] = Ab.rank()
    out["consistent"] = (out["rank"] == out["rank_Ab"])
    if out["consistent"]:
        sol, params = A.gauss_jordan_solve(b)
        out["general_sol"] = sol
        out["params"] = list(params)
        free = {p: 0 for p in params}
        out["particular"] = sol.subs(free)
    else:
        out["general_sol"], out["params"], out["particular"] = None, [], None

    # ---------------------------------------------------------- Tugas 3
    out["pinv"] = A.pinv()
    out["x_min"] = out["pinv"] * b if out["consistent"] else None
    out["x_min_norm"] = vec_norm(out["x_min"]) if out["consistent"] else None
    # vektor tegak lurus semua baris A = ruang null
    out["orth_check"] = [A * v for v in ns]

    # ---------------------------------------------------------- Tugas 4
    out["AtA"] = A.T * A
    out["Atb_inc"] = A.T * b_inc
    out["inc_consistent"] = (A.rank() == A.row_join(b_inc).rank())
    out["x_ls_min"] = out["pinv"] * b_inc
    out["res_ls"] = b_inc - A * out["x_ls_min"]
    out["res_ls_norm"] = vec_norm(out["res_ls"])
    # satu keluarga solusi normal equation
    try:
        sol4, params4 = out["AtA"].gauss_jordan_solve(out["Atb_inc"])
        out["ls_general"], out["ls_params"] = sol4, list(params4)
    except Exception:
        out["ls_general"], out["ls_params"] = None, []

    # ---------------------------------------------------------- Tugas 5
    lam = sp.Symbol("lambda")
    cp = A.charpoly(lam).as_expr()
    out["charpoly"] = sp.factor(cp)
    out["symmetric"] = (A == A.T)
    rat_roots = sp.roots(sp.Poly(cp, lam), filter="Q") if m == n else {}
    out["eigen_exact"] = (m == n) and sum(rat_roots.values()) == n
    if out["eigen_exact"]:
        eig = []
        for ev in sorted(rat_roots, key=lambda z: float(z)):
            vs = (A - ev * sp.eye(n)).nullspace()
            eig.append((ev, rat_roots[ev], vs))
        out["eigen"] = eig
        out["diagonalizable"] = (sum(len(e[2]) for e in eig) == n)
        if out["diagonalizable"]:
            P = sp.Matrix.hstack(*[v for e in eig for v in e[2]])
            D = sp.diag(*[e[0] for e in eig for _ in e[2]])
            out["P"], out["D"], out["Pinv"] = P, D, P.inv()
            out["diag_ok"] = (P * D * P.inv() == A)
    else:                                      # akar irasional / kompleks -> numerik
        An_ = np.array(A.tolist(), dtype=float)
        w, V = np.linalg.eig(An_)
        order = np.argsort(w.real)
        out["eigen"] = [(float(w[i].real), 1, [sp.Matrix(V[:, i].real)]) for i in order]
        out["diagonalizable"] = bool(np.linalg.matrix_rank(V) == n)
        out["diag_ok"] = None

    # ---------------------------------------------------------- Tugas 6
    out["kernel"] = ns
    out["range_basis"] = A.columnspace()
    out["rank_nullity_ok"] = (out["rank"] + out["nullity"] == n)

    # ---------------------------------------------------------- Tugas 7
    try:
        Lm, U, perm = A.LUdecomposition()
        out["L"], out["U"], out["perm"] = Lm, U, perm
        out["zero_pivots"] = [i + 1 for i in range(min(m, n)) if U[i, i] == 0]
        out["LU_ok"] = (Lm * U == A) if not perm else None
    except Exception:
        out["L"] = out["U"] = None
        out["zero_pivots"] = []
    An = np.array(A.tolist(), dtype=float)
    Uu, s, Vt = np.linalg.svd(An)
    out["svd_U"], out["svd_s"], out["svd_Vt"] = Uu, s, Vt
    out["svd_recon_err"] = float(np.linalg.norm(Uu @ np.diag(s) @ Vt - An))
    out["AtA_eig"] = [float(v) for v in np.sort(np.linalg.eigvalsh(An.T @ An))[::-1]]
    out["cond"] = float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")
    # sparsitas
    nnz = int(np.count_nonzero(An))
    dense_f64, dense_i32 = An.size * 8, An.size * 4
    csr = nnz * 8 + nnz * 4 + (m + 1) * 4          # data f64 + indices i32 + indptr i32
    coo = nnz * 8 + nnz * 4 + nnz * 4              # data f64 + row i32 + col i32
    out["sparse"] = dict(nnz=nnz, size=An.size, density=nnz / An.size,
                         dense_f64=dense_f64, dense_i32=dense_i32, csr=csr, coo=coo)
    return out


def build_report_numbers(res):
    """Ringkasan numerik dalam bentuk dict sederhana (untuk uji)."""
    return {
        "rank": res["rank"], "rank_Ab": res["rank_Ab"], "consistent": res["consistent"],
        "x_min": [str(v) for v in res["x_min"]] if res["x_min"] is not None else None,
        "res_norm": str(res["res_ls_norm"]),
        "eig": sorted([str(e[0]) for e in res["eigen"]]),
        "sv": [round(float(v), 6) for v in res["svd_s"]],
    }
