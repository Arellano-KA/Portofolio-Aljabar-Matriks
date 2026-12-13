"""Dashboard Streamlit - Portofolio Aljabar Matriks 2026 (Prodi S1 Kecerdasan Artifisial)
Topik 3: Arus pada rangkaian listrik.
Jalankan lokal:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import sympy as sp
import streamlit as st
import matplotlib.pyplot as plt

import solver as S
import plots as P

st.set_page_config(page_title="Portofolio Aljabar Matriks – Arus Rangkaian", page_icon="⚡", layout="wide")


def L(M):
    """Render matriks sympy sebagai LaTeX."""
    st.latex(sp.latex(M))


def Lx(prefix, M):
    st.latex(prefix + sp.latex(M))


def vecs_latex(vs):
    return r",\;".join(sp.latex(v) for v in vs) if vs else r"\varnothing"


def fig_show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚡ Input Model")
n = st.sidebar.slider("Ukuran matriks A (n × n)", 4, 6, 4, help="Panduan: 4×4 sampai 6×6")


def default_A(n):
    if n == 4:
        return np.array(S.A_DEFAULT)
    M = 2 * np.eye(n, dtype=int) - np.eye(n, k=1, dtype=int) - np.eye(n, k=-1, dtype=int)
    return M


def default_b(n):
    return np.array(S.B_DEFAULT) if n == 4 else np.ones(n, dtype=int)


def default_binc(n):
    if n == 4:
        return np.array(S.B_INCONSISTENT_DEFAULT)
    v = np.ones(n, dtype=int); v[-1] = 3
    return v


cols = [f"k{j+1}" for j in range(n)]
st.sidebar.markdown("**Matriks A** (koefisien, satuan Ω)")
A_df = st.sidebar.data_editor(pd.DataFrame(default_A(n), columns=cols, index=[f"p{i+1}" for i in range(n)]),
                              key=f"A_{n}")
st.sidebar.markdown("**Vektor b** (sumber tegangan, V)")
b_df = st.sidebar.data_editor(pd.DataFrame({"b": default_b(n)}, index=[f"p{i+1}" for i in range(n)]),
                              key=f"b_{n}")
st.sidebar.markdown("**b tidak konsisten** (satu data diubah – Tugas 4)")
bi_df = st.sidebar.data_editor(pd.DataFrame({"b'": default_binc(n)}, index=[f"p{i+1}" for i in range(n)]),
                               key=f"bi_{n}")
st.sidebar.caption("Ubah angka di tabel untuk mencoba matriks lain. Semua tab dihitung ulang otomatis.")

try:
    R = S.analyze(A_df.values.astype(float), b_df["b"].values.astype(float), bi_df["b'"].values.astype(float))
except Exception as e:
    st.error(f"Gagal menghitung: {e}")
    st.stop()

A, b, m = R["A"], R["b"], R["m"]
is_default = (n == 4 and A.tolist() == S.A_DEFAULT and b.T.tolist()[0] == S.B_DEFAULT)

# ------------------------------------------------------------------ header
st.title("Penerapan Matriks dan Berbagai Konsep Aljabar Linear dalam Analisis Arus Listrik pada Rangkaian Resistor")
st.caption("Portofolio Aljabar Matriks · Prodi S1 Kecerdasan Artifisial · Semester Gasal 2026/2027 · Topik 3: Arus pada rangkaian listrik")

tabs = st.tabs(["🧮 Solusi SPL", "1 Dependensi", "2 Konsistensi & Null", "3 Norma minimum",
                "4 Kuadrat terkecil", "5 Eigen", "6 Transformasi", "7 LU·SVD·Sparse"])

# ================================================================== SPL
with tabs[0]:
    st.subheader("Model dan solusi SPL  Ax = b")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Bentuk matriks**")
        st.latex(sp.latex(A) + sp.latex(sp.Matrix([sp.Symbol(f"I_{j+1}") for j in range(R['n'])])) + "=" + sp.latex(b))
        st.markdown("**Persamaan**")
        eqs = []
        for i in range(m):
            terms = [f"{sp.nsimplify(A[i, j])}I_{j+1}" for j in range(R["n"]) if A[i, j] != 0]
            eqs.append(" + ".join(terms) + f" = {sp.nsimplify(b[i])}")
        st.latex(r"\begin{aligned}" + r"\\".join(e.replace("=", "&=") for e in eqs) + r"\end{aligned}")
        st.markdown(f"**rank(A) = {R['rank']}**, **rank([A|b]) = {R['rank_Ab']}** → "
                    + ("✅ **konsisten**" if R["consistent"] else "❌ **tidak konsisten**"))
        if R["consistent"]:
            ps = R["params"]
            tsym = [sp.Symbol("t" if len(ps) == 1 else f"t_{i+1}") for i in range(len(ps))]
            gsol = R["general_sol"].subs(dict(zip(ps, tsym)))
            st.markdown("**Solusi umum** (parameter bebas = variabel bebas hasil eliminasi Gauss-Jordan)")
            st.latex(r"\mathbf{x}=" + sp.latex(gsol) + r",\quad " + ",".join(sp.latex(t) for t in tsym) + r"\in\mathbb{R}")
            st.info(f"Solusi **tidak tunggal**: {R['nullity']} parameter bebas." if R["nullity"] else "Solusi **tunggal**.")
        else:
            st.warning("Sistem tidak punya solusi eksak. Lihat tab 4 (kuadrat terkecil).")
    with c2:
        if R["consistent"]:
            x_show = R["x_min"]
            if is_default:
                fig_show(P.fig_circuit([float(v) for v in x_show]))
                st.caption("Arus yang ditampilkan: solusi norma minimum. Rangkaian ini hanya ilustrasi dari soal.")
            else:
                st.bar_chart(pd.DataFrame({"arus (A)": [float(v) for v in x_show]},
                                          index=[f"I{j+1}" for j in range(R["n"])]))
    with st.expander("⚠️ Catatan pemodelan fisik (baca sebelum menafsirkan)"):
        st.markdown(
            "- Matriks A pada soal adalah **model sistem persamaan yang diberikan**, bukan hasil turunan langsung dari gambar. "
            "Pada gambar semua R = 2 Ω, sedangkan A memuat entri 5, sehingga A tidak dapat diturunkan dari nilai resistor saja.\n"
            "- Baris 3 dan 4 identik → hanya **I₃ + I₄ = 2 A** yang dapat ditentukan. Ini sifat model, bukan galat hitung.\n"
            "- Rentang parameter yang 'masuk akal' (0 ≤ t ≤ 2) mengasumsikan arah arus mengikuti referensi dan arus tidak negatif.")
    with st.expander("Pemeriksaan numerik NumPy (bukan pengganti langkah manual)"):
        An = np.array(A.tolist(), float); bn = np.array(b.T.tolist()[0], float)
        st.write({"matrix_rank(A)": int(np.linalg.matrix_rank(An)),
                  "lstsq x (norma min)": np.round(np.linalg.lstsq(An, bn, rcond=None)[0], 6).tolist(),
                  "‖Ax − b‖": float(np.linalg.norm(An @ np.linalg.lstsq(An, bn, rcond=None)[0] - bn))})

# ================================================================== Tugas 1
with tabs[1]:
    st.subheader("Tugas 1 – Dependensi linier kolom, rank, basis, dimensi")
    st.markdown("Kolom bergantung linier ⇔ ada vektor tak nol c dengan **Ac = 0** (ruang null ≠ {0}).")
    st.markdown("**RREF(A)**"); L(R["rref_A"])
    st.markdown(f"Kolom pivot: {[p+1 for p in R['pivots']]}  →  **rank(A) = {R['rank']}**")
    if R["independent"]:
        st.success("Kolom-kolom A **bebas linier**.")
    else:
        st.error("Kolom-kolom A **bergantung linier**.")
        st.markdown("**Relasi antar-kolom:**")
        for r in R["col_relations"]:
            st.code(r)
    st.markdown("**Basis ruang kolom Col(A)** (kolom pivot A asli)")
    st.latex(vecs_latex(R["col_basis"]))
    st.markdown("**Basis ruang baris Row(A)**")
    st.latex(vecs_latex([v.T for v in R["row_basis"]]))
    st.markdown(f"**Dimensi:** ordo {R['m']}×{R['n']}, dim Col(A) = rank = **{R['rank']}**, "
                f"dim Null(A) = n − rank = **{R['nullity']}**")

# ================================================================== Tugas 2
with tabs[2]:
    st.subheader("Tugas 2 – Konsistensi, ruang null, solusi umum")
    st.markdown("**Syarat konsistensi (Rouché–Capelli):** SPL punya solusi ⇔ rank(A) = rank([A | b]).")
    st.markdown("**RREF [A | b]**"); L(R["rref_Ab"])
    st.markdown(f"rank(A) = {R['rank']}, rank([A|b]) = {R['rank_Ab']} → " + ("**konsisten**" if R["consistent"] else "**tidak konsisten**"))
    st.markdown("**Basis ruang null** Null(A) = {x : Ax = 0}")
    st.latex(vecs_latex(R["null_basis"]))
    if R["consistent"] and R["nullity"] == 1:
        v = R["null_basis"][0]; xp = R["particular"]
        lo, hi = -np.inf, np.inf
        for i in range(R["n"]):
            c0, c1 = float(xp[i]), float(v[i])      # x_i(t) = c0 + c1 t >= 0
            if c1 > 0: lo = max(lo, -c0 / c1)
            elif c1 < 0: hi = min(hi, -c0 / c1)
            elif c0 < 0: lo, hi = 1, 0
        st.markdown(f"**Rentang parameter yang masuk akal** (semua arus ≥ 0): **{lo:g} ≤ t ≤ {hi:g}**"
                    if np.isfinite(lo) and np.isfinite(hi) else
                    f"**Rentang parameter (arus ≥ 0):** t ∈ [{lo:g}, {hi:g}]")
        st.markdown("**Tafsir fisik:** vektor null adalah *arus sirkulasi internal* yang tidak mengubah hasil pengukuran/persamaan "
                    "(Ax tetap). Pada model ini ia menggeser arus antara dua cabang yang persamaannya identik; "
                    "total I₃ + I₄ tetap, pembagian arusnya tidak dapat ditentukan.")
        if np.isfinite(lo) and np.isfinite(hi):
            fig_show(P.fig_solution_family([float(z) for z in xp], [float(z) for z in v], lo, hi))
    elif not R["consistent"]:
        st.warning("b tidak konsisten → tidak ada solusi eksak.")

# ================================================================== Tugas 3
with tabs[3]:
    st.subheader("Tugas 3 – Ortogonalitas dan solusi norma minimum")
    st.markdown("Vektor v tegak lurus terhadap **setiap baris A** ⇔ Av = 0 ⇔ v ∈ Null(A) = Row(A)^⊥.")
    for v, chk in zip(R["null_basis"], R["orth_check"]):
        st.latex(r"\mathbf v=" + sp.latex(v) + r",\quad A\mathbf v=" + sp.latex(chk))
    if R["consistent"]:
        st.markdown("**Solusi norma minimum** = solusi yang terletak di Row(A) (tegak lurus ruang null), yaitu x⁺ = A⁺b.")
        st.latex(r"\mathbf x_{\min}=A^{+}\mathbf b=" + sp.latex(R["x_min"]) + r",\quad \|\mathbf x_{\min}\|=" + sp.latex(R["x_min_norm"]))
        if R["nullity"] == 1:
            v = R["null_basis"][0]; xp = R["particular"]
            t_star = float(-(xp.T * v)[0] / (v.T * v)[0])
            fig_show(P.fig_norm_curve([float(z) for z in xp], [float(z) for z in v], t_star))
            st.caption("‖x(t)‖² adalah parabola dalam t; minimumnya pada t* (turunan = 0).")
    else:
        st.warning("b tidak konsisten.")

# ================================================================== Tugas 4
with tabs[4]:
    st.subheader("Tugas 4 – Data tidak konsisten: kuadrat terkecil dan residual")
    bi = R["b_inc"]
    st.latex(r"\mathbf b'=" + sp.latex(bi))
    st.markdown(("Sistem **tidak konsisten**" if not R["inc_consistent"] else "⚠️ b' ternyata masih konsisten (ubah satu data lagi)")
                + " → gunakan **persamaan normal** AᵀA x̂ = Aᵀb'.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("AᵀA"); L(R["AtA"])
    with c2:
        st.markdown("Aᵀb'"); L(R["Atb_inc"])
    if R["ls_general"] is not None:
        ps = R["ls_params"]; tsym = [sp.Symbol("t" if len(ps) == 1 else f"t_{i+1}") for i in range(len(ps))]
        st.markdown("**Himpunan solusi kuadrat terkecil**")
        st.latex(r"\hat{\mathbf x}=" + sp.latex(R["ls_general"].subs(dict(zip(ps, tsym)))))
    st.markdown("**Solusi kuadrat terkecil norma minimum** x̂ = A⁺b'")
    st.latex(r"\hat{\mathbf x}=" + sp.latex(R["x_ls_min"]))
    st.markdown("**Residual** r = b' − Ax̂")
    st.latex(r"\mathbf r=" + sp.latex(R["res_ls"]) + r",\quad \|\mathbf r\|=" + sp.latex(R["res_ls_norm"]))
    chk = sp.simplify(A.T * R["res_ls"])
    st.markdown("Pemeriksaan ortogonalitas residual: Aᵀr = 0 → " + ("✅" if chk == sp.zeros(R["n"], 1) else "❌"))
    st.latex(r"A^{T}\mathbf r=" + sp.latex(chk))
    fig_show(P.fig_residual([float(z) for z in bi], [float(z) for z in (A * R["x_ls_min"])]))

# ================================================================== Tugas 5
with tabs[5]:
    st.subheader("Tugas 5 – Nilai eigen, vektor eigen, diagonalisasi")
    st.markdown("Persamaan karakteristik det(A − λI) = 0")
    st.latex(r"\det(A-\lambda I)=" + sp.latex(R["charpoly"]) + "=0")
    rows = []
    for ev, mult, vs in R["eigen"]:
        rows.append({"λ": str(ev), "multiplisitas": mult, "vektor eigen": "; ".join(str(list(v)) for v in vs)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if R["diagonalizable"] and R.get("diag_ok") is not None:
        st.markdown("**Diagonalisasi** A = P D P⁻¹ (kolom P = vektor eigen)")
        c1, c2, c3 = st.columns(3)
        with c1: st.markdown("P"); L(R["P"])
        with c2: st.markdown("D"); L(R["D"])
        with c3: st.markdown("P⁻¹"); L(R["Pinv"])
        st.markdown("Verifikasi PDP⁻¹ = A: " + ("✅" if R["diag_ok"] else "❌"))
    elif R["diagonalizable"] is False:
        st.error("A tidak dapat didiagonalisasi (vektor eigen bebas kurang dari n).")
    if R["symmetric"]:
        st.info("A simetris → dapat didiagonalisasi secara **ortogonal** (A = QDQᵀ, P⁻¹ = Pᵀ jika vektor eigen dinormalkan).")
    fig_show(P.fig_eigen(A, R["eigen"]))

# ================================================================== Tugas 6
with tabs[6]:
    st.subheader("Tugas 6 – Transformasi linier T(x) = Ax")
    xs = st.text_input("Vektor x (pisahkan koma)", value=",".join(str(v) for v in range(1, R["n"] + 1)))
    try:
        xv = sp.Matrix([sp.nsimplify(z) for z in xs.split(",")])
        if xv.shape[0] != R["n"]:
            raise ValueError
        st.latex(r"T(\mathbf x)=A\mathbf x=" + sp.latex(A * xv))
    except Exception:
        st.warning(f"Masukkan {R['n']} bilangan dipisah koma.")
    st.markdown("**Kernel** ker(T) = Null(A)"); st.latex(r"\ker T=\operatorname{span}\{" + vecs_latex(R["kernel"]) + r"\}")
    st.markdown("**Range** R(T) = Col(A), basis:"); st.latex(r"\operatorname{R}(T)=\operatorname{span}\{" + vecs_latex(R["range_basis"]) + r"\}")
    st.markdown("**Teorema rank–nullity:** rank(T) + nullity(T) = n")
    st.latex(rf"{R['rank']}+{R['nullity']}={R['rank']+R['nullity']}\;=\;n={R['n']}\quad" + (r"\checkmark" if R["rank_nullity_ok"] else r"\times"))
    fig_show(P.fig_transform_square(np.array(A.tolist(), float)[:2, :2]))
    st.caption("Ilustrasi 2D memakai blok kiri-atas 2×2 dari A (bidang x₁–x₂). Panah hijau = arah vektor eigen blok tsb.")

# ================================================================== Tugas 7
with tabs[7]:
    st.subheader("Tugas 7 – LU, pivot nol, SVD, pseudoinvers, sparsitas")
    if R["L"] is not None:
        c1, c2 = st.columns(2)
        with c1: st.markdown("**L**"); L(R["L"])
        with c2: st.markdown("**U**"); L(R["U"])
        if R["perm"]:
            st.warning(f"Terjadi pertukaran baris: {R['perm']} → A = PLU.")
        if R["zero_pivots"]:
            st.error(f"**Pivot nol** pada posisi U[i,i], i = {R['zero_pivots']} → A **singular** (det A = 0, tidak punya invers).")
        else:
            st.success("Semua pivot ≠ 0.")
    st.markdown("**SVD** A = UΣVᵀ  (σᵢ = √λᵢ(AᵀA))")
    st.write("Nilai singular σ:", [round(float(v), 6) for v in R["svd_s"]], "· λ(AᵀA):", [round(v, 6) for v in R["AtA_eig"]])
    st.caption(f"Galat rekonstruksi ‖UΣVᵀ − A‖ = {R['svd_recon_err']:.2e}")
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown("U"); st.dataframe(pd.DataFrame(np.round(R["svd_U"], 4)), hide_index=True)
    with c2: st.markdown("Σ"); st.dataframe(pd.DataFrame(np.round(np.diag(R["svd_s"]), 4)), hide_index=True)
    with c3: st.markdown("Vᵀ"); st.dataframe(pd.DataFrame(np.round(R["svd_Vt"], 4)), hide_index=True)
    if R["symmetric"]:
        st.info("A simetris semidefinit positif → nilai singular = nilai eigen, dan U = V.")
    st.markdown("**Pseudoinvers** A⁺ = VΣ⁺Uᵀ"); L(R["pinv"])
    fig_show(P.fig_svd(R["svd_s"]))
    sp_ = R["sparse"]
    st.markdown("**Sparsitas dan ukuran penyimpanan**")
    st.dataframe(pd.DataFrame({
        "Format": ["Dense float64", "Dense int32", "CSR (f64 + idx int32)", "COO (f64 + 2 idx int32)"],
        "Byte": [sp_["dense_f64"], sp_["dense_i32"], sp_["csr"], sp_["coo"]]}), hide_index=True)
    st.write(f"nnz = {sp_['nnz']} dari {sp_['size']} elemen · kepadatan = {sp_['density']:.0%}")
    if sp_["csr"] >= sp_["dense_f64"] * 0.9:
        st.warning("Pada matriks sekecil ini (kepadatan tinggi) format sparse **hampir tidak menghemat memori**; "
                   "keuntungannya baru nyata untuk matriks besar dengan kepadatan rendah.")
    fig_show(P.fig_sparsity(np.array(A.tolist(), float), np.array(R["L"].tolist(), float) if R["L"] is not None else None,
                            np.array(R["U"].tolist(), float) if R["U"] is not None else None))
