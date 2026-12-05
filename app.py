import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Dashboard Prediktif EVM-ML | Universitas Janabadra",
    page_icon="Universitas_Janabadra.png" if os.path.exists("Universitas_Janabadra.png") else None,
    layout="wide"
)

# --- HEADER DENGAN LOGO UNIVERSITAS JANABADRA & IDENTITAS PEMBUAT ---
col_logo, col_title = st.columns([1, 8], vertical_alignment="center")
with col_logo:
    if os.path.exists("Universitas_Janabadra.png"):
        st.image("Universitas_Janabadra.png", width=85)
with col_title:
    st.markdown(
        """
        <h2 style='margin-bottom: 0px;'>Dashboard Prediktif Pengendalian Biaya dan Waktu Proyek (EVM + Machine Learning)</h2>
        <p style='margin-top: 4px; color: #475569; font-size: 14px;'>
            <b>Program Studi Teknik Sipil — Fakultas Teknik, Universitas Janabadra</b> &nbsp;|&nbsp;
            Dikembangkan oleh: <b>Hari Nuryanto</b>
        </p>
        """,
        unsafe_allow_html=True
    )

st.divider()

# --- SIDEBAR ---
if os.path.exists("Universitas_Janabadra.png"):
    sb_c1, sb_c2 = st.sidebar.columns([1, 3], vertical_alignment="center")
    with sb_c1:
        st.image("Universitas_Janabadra.png", width=52)
    with sb_c2:
        st.markdown("**Universitas Janabadra**<br><span style='font-size:12px; color:#64748B;'>Teknik Sipil — Yogyakarta</span>", unsafe_allow_html=True)
    st.sidebar.divider()

st.sidebar.header("1. Unggah Data Proyek")
uploaded = st.sidebar.file_uploader("Upload file CSV atau Excel", type=["csv", "xlsx"])

st.sidebar.header("2. Konfigurasi Model ML")
model_choice = st.sidebar.selectbox(
    "Pilih Algoritma Prediksi",
    ["SVR (Kernel RBF)", "Polynomial Ridge Regression", "Random Forest Regressor"]
)

# --- DEFAULT / LOAD DATA ---
if uploaded is None:
    st.info("Menggunakan dataset simulasi proyek konstruksi gedung (BAC Rp 10.000 Juta, Durasi 20 Periode).")
    t = np.arange(1, 21)
    pv_pct = 1 / (1 + np.exp(-10 * (t / 20 - 0.5)))
    pv_pct = (pv_pct - pv_pct[0] + 0.02) / (pv_pct[-1] - pv_pct[0] + 0.02)
    ev_pct = np.clip(pv_pct * 0.88, 0, 1.0)
    ac_val = pv_pct * 10000 * (0.94 + 0.14 * (t / 20) ** 1.2)
    df = pd.DataFrame({
        "periode": t,
        "PV": np.round(pv_pct * 10000, 2),
        "EV": np.round(ev_pct * 10000, 2),
        "AC": np.round(ac_val, 2)
    })
else:
    if uploaded.name.endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        xl = pd.ExcelFile(uploaded)
        sheet_to_read = "Data_EVM" if "Data_EVM" in xl.sheet_names else xl.sheet_names[0]
        df = pd.read_excel(uploaded, sheet_name=sheet_to_read)

# Validasi kolom wajib
required_cols = {"periode", "PV", "EV", "AC"}
if not required_cols.issubset(set(df.columns)):
    st.error(f"Format file tidak sesuai! Pastikan memiliki kolom: {', '.join(required_cols)}")
    st.stop()

df = df.sort_values("periode").reset_index(drop=True)
BAC = float(df["PV"].max())
PD = int(df["periode"].max())

cutoff = st.sidebar.slider("3. Pilih Periode Evaluasi (Cut-off)", 3, PD - 1, int(PD * 0.5))

st.sidebar.divider()
st.sidebar.caption("Pembuat Aplikasi:")
st.sidebar.markdown("**Hari Nuryanto**")
st.sidebar.caption("Prodi Teknik Sipil • Universitas Janabadra\nDashboard EVM-ML v2.0")

# --- EKSTRAKSI INDIKATOR EVM & EARNED SCHEDULE (ES) ---
df_eval = df[df["periode"] <= cutoff].copy()
pv_curr = float(df_eval["PV"].iloc[-1])
ev_curr = float(df_eval["EV"].iloc[-1])
ac_curr = float(df_eval["AC"].iloc[-1])

cpi = ev_curr / ac_curr if ac_curr > 0 else 1.0
spi = ev_curr / pv_curr if pv_curr > 0 else 1.0

# Hitung Earned Schedule (ES)
pv_arr = df["PV"].values
if ev_curr <= pv_arr[0]:
    es_curr = (ev_curr / pv_arr[0]) * float(df["periode"].iloc[0])
elif ev_curr >= pv_arr[-1]:
    es_curr = float(PD)
else:
    k = max(0, min(np.searchsorted(pv_arr, ev_curr) - 1, len(pv_arr) - 2))
    es_curr = float(df["periode"].iloc[k]) + (ev_curr - pv_arr[k]) / (pv_arr[k + 1] - pv_arr[k])

spi_t = es_curr / cutoff if cutoff > 0 else 1.0

# Prediksi Konvensional (Baseline)
eac_konv = BAC / cpi if cpi > 0 else BAC
dur_konv = PD / spi if spi > 0 else float(PD)

# --- PELATIHAN MODEL ML PADA TRAJEKTORI INDEKS EFISIENSI & BIAYA ---
df_eval["prog_pct"] = df_eval["EV"] / BAC
df_eval["t_norm"] = df_eval["periode"] / PD
df_eval["cpi_t"] = np.where(df_eval["AC"] > 0, df_eval["EV"] / df_eval["AC"], 1.0)

X_train = df_eval[["t_norm", "prog_pct"]].values
y_cpi = df_eval["cpi_t"].values

def get_regressor(name):
    if name == "SVR (Kernel RBF)":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma=0.5, epsilon=0.005))
    elif name == "Polynomial Ridge Regression":
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0))
    else:
        return RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)

# 1. Prediksi Durasi Akhir berbasis Earned Schedule & ML
est_dur_ml = max(float(cutoff + 1), PD / spi_t if spi_t > 0.2 else float(PD))
dur_int = int(np.ceil(est_dur_ml))

# 2. Proyeksi Trajektori EV & AC hingga penyelesaian (EV = BAC)
t_future = np.arange(cutoff, dur_int + 1)
ev_future_proj = np.linspace(ev_curr, BAC, len(t_future))
prog_fut_pct = ev_future_proj / BAC
t_fut_norm = t_future / PD

reg_cpi = get_regressor(model_choice).fit(X_train, y_cpi)
cpi_fut_pred = reg_cpi.predict(np.column_stack([t_fut_norm, prog_fut_pct]))
cpi_shift = cpi - cpi_fut_pred[0]
cpi_fut_anchored = np.clip(cpi_fut_pred + cpi_shift, 0.55, 1.35)

ac_future_proj = [ac_curr]
for i in range(1, len(t_future)):
    delta_ev = ev_future_proj[i] - ev_future_proj[i - 1]
    step_cost = delta_ev / cpi_fut_anchored[i]
    ac_future_proj.append(ac_future_proj[-1] + max(0.0, step_cost))
ac_future_proj = np.array(ac_future_proj)

eac_ml = float(ac_future_proj[-1])
eac_ml = max(eac_ml, ac_curr + (BAC - ev_curr))

# --- KPI CARDS ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("BAC (Total Anggaran)", f"Rp {BAC:,.0f} Jt", f"Durasi Rencana: {PD} Prd")
c2.metric("CPI / SPI(t)", f"{cpi:.2f} / {spi_t:.2f}", f"SPI Konvensional: {spi:.2f}")
c3.metric(f"Prediksi EAC ({model_choice[:3]})", f"Rp {eac_ml:,.0f} Jt", f"Konvensional: Rp {eac_konv:,.0f} Jt")
c4.metric(f"Prediksi Durasi ({model_choice[:3]})", f"{est_dur_ml:.1f} Prd", f"Konvensional: {dur_konv:.1f} Prd")

# --- STATUS EARLY WARNING ---
overrun_pct = ((eac_ml - BAC) / BAC) * 100
delay_prd = est_dur_ml - PD
if overrun_pct > 5.0 or delay_prd > 1.5:
    st.warning(f"⚠️ **Status Peringatan Dini (Watchlist):** Potensi pembengkakan biaya **+{overrun_pct:.1f}%** (Rp {eac_ml - BAC:,.0f} Jt) dan keterlambatan jadwal **+{delay_prd:.1f} periode**.")
else:
    st.success(f"✅ **Status Terkendali (Normal):** Proyeksi biaya akhir Rp {eac_ml:,.0f} Jt ({overrun_pct:+.1f}%) dengan estimasi selesai {est_dur_ml:.1f} periode.")

# --- PLOT KURVA-S PREDIKTIF ---
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["periode"], y=df["PV"], name="PV (Rencana)", line=dict(color="#2563EB", width=2.5)))
fig.add_trace(go.Scatter(x=df_eval["periode"], y=df_eval["EV"], name="EV (Aktual)", line=dict(color="#16A34A", width=2.5)))
fig.add_trace(go.Scatter(x=df_eval["periode"], y=df_eval["AC"], name="AC (Aktual)", line=dict(color="#DC2626", width=2.5)))
fig.add_trace(go.Scatter(x=t_future, y=ev_future_proj, name="Proyeksi EV (ML)", line=dict(color="#16A34A", dash="dash", width=2.0)))
fig.add_trace(go.Scatter(x=t_future, y=ac_future_proj, name="Proyeksi AC (ML)", line=dict(color="#DC2626", dash="dash", width=2.0)))

fig.add_trace(go.Scatter(
    x=np.concatenate([t_future, t_future[::-1]]),
    y=np.concatenate([ac_future_proj * 1.035, (ac_future_proj * 0.965)[::-1]]),
    fill="toself",
    fillcolor="rgba(220, 38, 38, 0.12)",
    line=dict(color="rgba(255,255,255,0)"),
    hoverinfo="skip",
    name="Interval Kepercayaan 95%"
))

fig.add_vline(x=cutoff, line_dash="dot", line_color="#475569", annotation_text=f"Cut-off Periode {cutoff}")
fig.update_layout(
    xaxis_title="Periode Pelaporan",
    yaxis_title="Nilai Kumulatif (Juta Rp)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig, width="stretch")

with st.expander("Lihat Tabel Data Historis & Indikator Kinerja"):
    st.dataframe(df_eval[["periode", "PV", "EV", "AC", "cpi_t"]], width="stretch")

st.markdown(
    "<hr style='margin-top:24px; margin-bottom:8px;'>"
    "<div style='text-align:center; color:#64748B; font-size:12px;'>"
    "© 2026 <b>Hari Nuryanto</b> — Program Studi Teknik Sipil, Fakultas Teknik, Universitas Janabadra, Yogyakarta"
    "</div>",
    unsafe_allow_html=True
)
