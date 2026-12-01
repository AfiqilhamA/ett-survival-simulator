import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

# ==========================================================
# 1. PAGE CONFIG & BULLETPROOF LIGHT CLINICAL CSS
# ==========================================================
st.set_page_config(
    page_title="ETT Longevity — Clinical Decision Support",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        color-scheme: light !important;
        --primary-color: #0F766E !important;
        --background-color: #F4F7FA !important;
        --secondary-background-color: #FFFFFF !important;
        --text-color: #0F172A !important;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #F4F7FA !important;
        color: #0F172A !important;
    }

    #MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background-color: #F4F7FA !important;
    }

    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 3rem !important;
        max-width: 1440px !important;
    }

    /* Sidebar terang & kontras tinggi */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
        opacity: 1 !important;
        font-size: 0.80rem !important;
        line-height: 1.45 !important;
    }

    /* Expander & Checkbox tetap terang (anti dark-mode bleed) */
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        margin-bottom: 0.5rem !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        font-weight: 600 !important;
    }
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label * {
        color: #0F172A !important;
        opacity: 1 !important;
    }

    /* Label widget */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] *,
    [data-testid="stMain"] label,
    [data-testid="stMain"] label p,
    [data-testid="stMain"] label span {
        color: #1E293B !important;
        font-weight: 600 !important;
        font-size: 0.83rem !important;
        opacity: 1 !important;
    }

    /* Dropdown: putih murni + border tipis + teks hitam */
    [data-baseweb="select"],
    [data-baseweb="select"] > div,
    [data-baseweb="select"] > div > div,
    [data-baseweb="select"] [role="combobox"],
    [data-baseweb="select"] input {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }
    [data-baseweb="select"] > div {
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }
    [data-baseweb="select"] > div:hover,
    [data-baseweb="select"] > div:focus-within {
        border-color: #0F766E !important;
        box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.12) !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }
    [data-baseweb="select"] svg {
        fill: #334155 !important;
        color: #334155 !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    ul[role="listbox"] {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.10) !important;
    }
    ul[role="listbox"] li,
    ul[role="listbox"] [role="option"],
    ul[role="listbox"] li * {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    ul[role="listbox"] li:hover,
    ul[role="listbox"] li:hover *,
    ul[role="listbox"] li[aria-selected="true"],
    ul[role="listbox"] li[aria-selected="true"] * {
        background: #F0FDFA !important;
        background-color: #F0FDFA !important;
        color: #0F766E !important;
        font-weight: 600 !important;
    }

    /* Navigasi Tab Kustom */
    button[kind="primary"],
    button[data-testid="baseButton-primary"],
    button[data-testid="stBaseButton-primary"] {
        background-color: #0F766E !important;
        border: 1.5px solid #0F766E !important;
        border-radius: 10px !important;
        padding: 0.62rem 1rem !important;
        box-shadow: 0 2px 6px rgba(15, 118, 110, 0.22) !important;
    }
    button[kind="primary"] *,
    button[data-testid="baseButton-primary"] *,
    button[data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 700 !important;
        font-size: 0.86rem !important;
        opacity: 1 !important;
    }
    button[kind="secondary"],
    button[data-testid="baseButton-secondary"],
    button[data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 0.62rem 1rem !important;
    }
    button[kind="secondary"] *,
    button[data-testid="baseButton-secondary"] *,
    button[data-testid="stBaseButton-secondary"] * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        opacity: 1 !important;
    }
    button[kind="secondary"]:hover,
    button[data-testid="baseButton-secondary"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #F0FDFA !important;
        border-color: #0F766E !important;
    }

    /* Tombol Download */
    .stDownloadButton button {
        background-color: #0F766E !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.05rem !important;
    }
    .stDownloadButton button * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Slider & Radio */
    [data-baseweb="slider"] [role="slider"] {
        background-color: #0F766E !important;
        border: 2px solid #FFFFFF !important;
        box-shadow: 0 0 0 1.5px #0F766E !important;
    }
    [data-baseweb="slider"] > div > div > div:first-child {
        background-color: #0F766E !important;
    }
    [data-testid="stSliderThumbValue"] {
        color: #0F766E !important;
        font-weight: 700 !important;
    }
    [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {
        color: #475569 !important;
        opacity: 1 !important;
    }
    div[role="radiogroup"] label > div:first-child {
        background-color: #FFFFFF !important;
        border: 2px solid #94A3B8 !important;
    }
    div[role="radiogroup"] label:has(input:checked) > div:first-child {
        background-color: #0F766E !important;
        border-color: #0F766E !important;
    }
    div[role="radiogroup"] label p,
    div[role="radiogroup"] label span {
        color: #0F172A !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        opacity: 1 !important;
    }
    [data-testid="stImageCaption"] {
        color: #475569 !important;
        opacity: 1 !important;
        font-weight: 500 !important;
    }

    /* Kartu container */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: transparent !important;
    }

    /* Header & Strip KPI */
    .app-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #CBD5E1;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .app-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0F766E;
        margin-bottom: 0.25rem;
    }
    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 0.3rem;
    }
    .status-pill {
        background: #CCFBF1;
        color: #115E59;
        border: 1px solid #5EEAD4;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #334155;
        margin-top: 0.42rem;
        line-height: 1.38;
    }
    .delta-pos { color: #047857; font-weight: 700; }
    .delta-neg { color: #B91C1C; font-weight: 700; }

    /* Kartu Insights */
    .insight-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 3px solid #0F766E;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .insight-card.warn { border-top-color: #D97706; }
    .insight-card.info { border-top-color: #1D4ED8; }
    .insight-tag {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0F766E;
        margin-bottom: 0.3rem;
    }
    .insight-card.warn .insight-tag { color: #B45309; }
    .insight-card.info .insight-tag { color: #1D4ED8; }
    .insight-headline {
        font-size: 0.90rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
    }
    .insight-body {
        font-size: 0.81rem;
        color: #334155;
        line-height: 1.5;
        margin: 0;
    }

    .section-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.15rem 0;
    }
    .section-desc {
        font-size: 0.81rem;
        color: #475569;
        margin: 0 0 0.75rem 0;
    }

    .reason-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0F766E;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .reason-box h4 {
        margin: 0 0 0.4rem 0;
        font-size: 0.94rem;
        font-weight: 700;
        color: #0F172A;
    }
    .reason-box p {
        margin: 0;
        font-size: 0.84rem;
        color: #334155;
        line-height: 1.55;
    }

    .method-note {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.79rem;
        color: #78350F;
        line-height: 1.5;
        margin-bottom: 1rem;
    }

    /* Tabel HTML Klinis */
    .table-wrap {
        width: 100%;
        overflow-x: auto;
        border-radius: 8px;
        border: 1px solid #CBD5E1;
    }
    .clean-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.82rem;
        background: #FFFFFF;
    }
    .clean-table th {
        text-align: left;
        padding: 0.72rem 0.85rem;
        background: #F1F5F9;
        color: #1E293B;
        font-weight: 700;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        border-bottom: 1px solid #CBD5E1;
        white-space: nowrap;
    }
    .clean-table td {
        padding: 0.75rem 0.85rem;
        border-bottom: 1px solid #E2E8F0;
        color: #0F172A;
        vertical-align: top;
        line-height: 1.48;
    }
    .clean-table tbody tr:hover { background-color: #F8FAFC; }
    .clean-table tr:last-child td { border-bottom: none; }

    .badge {
        display: inline-block;
        padding: 0.22rem 0.55rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .badge-risk { background: #FEF2F2; color: #B91C1C; border: 1px solid #FCA5A5; }
    .badge-safe { background: #ECFDF5; color: #047857; border: 1px solid #6EE7B7; }
    .badge-neutral { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
    .badge-warn { background: #FFFBEB; color: #B45309; border: 1px solid #FCD34D; }

    .insight-cell {
        background: #F0FDFA;
        border-left: 3px solid #0F766E;
        padding: 0.48rem 0.65rem;
        border-radius: 4px;
        color: #134E4A;
        font-size: 0.80rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_DIR = os.path.join("artifacts", "models")
TABLE_PATH = os.path.join("artifacts", "tables", "hasil_analisis_survival.xlsx")
FIG_DIR = os.path.join("artifacts", "figures")
PALETTE = ["#0F766E", "#1D4ED8", "#D97706", "#7C3AED"]


def hex_to_rgba(hex_color, alpha=0.14):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ==========================================================
# 2. LOADERS (TERMASUK ENSEMBLE 95% CI)
# ==========================================================
@st.cache_resource
def load_assets():
    with open(os.path.join(MODEL_DIR, "schema.json"), "r", encoding="utf-8") as f:
        schema = json.load(f)
    surv_model = joblib.load(os.path.join(MODEL_DIR, "best_prob_survival.joblib"))
    succ_model = joblib.load(os.path.join(MODEL_DIR, "best_prob_success.joblib"))

    ci_surv_path = os.path.join(MODEL_DIR, "ci_models_survival.joblib")
    ci_succ_path = os.path.join(MODEL_DIR, "ci_models_success.joblib")
    ci_surv_models = joblib.load(ci_surv_path) if os.path.exists(ci_surv_path) else []
    ci_succ_models = joblib.load(ci_succ_path) if os.path.exists(ci_succ_path) else []

    meta_path = os.path.join(MODEL_DIR, "model_metadata.json")
    model_meta = json.load(open(meta_path, "r", encoding="utf-8")) if os.path.exists(meta_path) else {}

    bg_df = None
    feature_cols = list(schema["num_cols"].keys()) + list(schema["cat_cols"].keys())
    data_path = "dummy_dental_ett_survival_1200.csv"
    if os.path.exists("config.yaml"):
        with open("config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_path = cfg.get("data_path", data_path)

    if os.path.exists(data_path):
        raw_df = pd.read_csv(data_path)
        if all(c in raw_df.columns for c in feature_cols):
            bg_df = raw_df[feature_cols].dropna().sample(
                n=min(30, len(raw_df)), random_state=42
            ).reset_index(drop=True)

    if bg_df is None:
        fallback = {c: stats["median"] for c, stats in schema["num_cols"].items()}
        for c, opts in schema["cat_cols"].items():
            fallback[c] = opts[0]
        bg_df = pd.DataFrame([fallback])

    return schema, surv_model, succ_model, ci_surv_models, ci_succ_models, model_meta, bg_df


def safe_prob(surv_fn, year):
    t_min, t_max = surv_fn.domain
    if year < t_min:
        return 1.0
    if year > t_max:
        return float(surv_fn(t_max))
    return float(surv_fn(year))


def compute_rmst(surv_fn, horizon=15.0):
    grid = np.linspace(0.0, horizon, 151)
    vals = np.array([safe_prob(surv_fn, t) for t in grid])
    return float(np.sum(0.5 * (vals[:-1] + vals[1:]) * np.diff(grid)))


def compute_ci_band(ci_models, X_in, t_grid):
    """Hitung persentil 2.5% dan 97.5% kurva S(t) dari ensemble cluster-bootstrap."""
    if not ci_models:
        return None
    curves = []
    for m in ci_models:
        fn = m.predict_survival_function(X_in)[0]
        curves.append([safe_prob(fn, float(t)) for t in t_grid])
    arr = np.asarray(curves)
    lo = np.percentile(arr, 2.5, axis=0)
    hi = np.percentile(arr, 97.5, axis=0)
    return lo, hi


def ci_at_year(ci_band, t_grid, year):
    if ci_band is None:
        return None, None
    lo_arr, hi_arr = ci_band
    lo_v = float(np.interp(year, t_grid, lo_arr))
    hi_v = float(np.interp(year, t_grid, hi_arr))
    return lo_v, hi_v


def fmt_label(text):
    return str(text).replace("_", " ").title()


# ==========================================================
# 3. ENGINE ATRIBUSI LOKAL & RASIONAL KLINIS
# ==========================================================
def compute_local_drivers(model, patient_row, bg_df, horizon=10.0):
    base_fns = model.predict_survival_function(bg_df)
    base_fail = float(np.mean([1.0 - safe_prob(fn, horizon) for fn in base_fns]))

    cols = list(bg_df.columns)
    frames = []
    for col in cols:
        mod = bg_df.copy()
        mod[col] = patient_row[col]
        frames.append(mod)

    stacked = pd.concat(frames, ignore_index=True)
    all_fns = model.predict_survival_function(stacked)

    n_bg = len(bg_df)
    impacts = []
    for idx, col in enumerate(cols):
        chunk = all_fns[idx * n_bg : (idx + 1) * n_bg]
        mean_fail = float(np.mean([1.0 - safe_prob(fn, horizon) for fn in chunk]))
        delta_pct = (mean_fail - base_fail) * 100.0
        impacts.append({"feature": col, "value": patient_row[col], "delta_fail_pct": delta_pct})

    return pd.DataFrame(impacts).sort_values("delta_fail_pct", key=abs, ascending=False)


def get_clinical_cause_effect_insight(feature, value):
    val_str = str(value)
    if feature == "patient_age":
        age = float(value)
        if age >= 55:
            return (
                "Usia lebih lanjut berasosiasi dengan sklerosis dentin, penurunan elastisitas gigi, dan akumulasi kelelahan oklusal.",
                "Berkaitan dengan kenaikan risiko fraktur akar vertikal dan kegagalan integritas tepi jangka panjang.",
                "Jadwalkan evaluasi radiografis rutin tiap 6–12 bulan dan prioritaskan desain proteksi cusp (crown) bila struktur koronal tipis.",
            )
        if age <= 35:
            return (
                "Jaringan periodontal dan struktur dentin dewasa muda umumnya masih lebih elastis dan adaptif.",
                "Mendukung stabilitas restorasi jangka panjang selama kebersihan mulut dan oklusi terkontrol.",
                "Pertahankan jaringan gigi sehat secara konservatif disertai edukasi kontrol plak berkala.",
            )
        return (
            "Usia paruh baya berada pada rentang risiko fisiologis moderat.",
            "Umur restorasi lebih banyak dipengaruhi oleh kondisi lokal gigi (ferrule, posisi gigi, material).",
            "Fokuskan mitigasi pada kualitas restorasi akhir dan pemeriksaan kontak oklusal tahunan.",
        )

    if feature == "ferrule":
        if val_str == "No":
            return (
                "Ketiadaan ferrule (< 2 mm dinding dentin sehat) menghilangkan efek pengikat alami di servikal gigi.",
                "Beban kunyah terkonsentrasi langsung ke pasak/akar sehingga berisiko memicu debonding hingga patah akar.",
                "Prioritas mitigasi: evaluasi kemungkinan crown lengthening atau ekstrusi ortodontik agar tercipta ferrule ≥ 2 mm.",
            )
        return (
            "Efek ferrule (≥ 2 mm) menyebarkan tekanan kunyah secara merata di sekeliling servikal gigi.",
            "Berperan sebagai protektor biomekanik utama yang menekan risiko fraktur akar.",
            "Pertahankan dinding servikal sehat saat preparasi; kondisi ini mendukung prognosis jangka panjang.",
        )

    if feature == "tooth_type":
        if val_str == "Molar":
            return (
                "Gigi molar menanggung beban kunyah terbesar di lengkung rahang dengan anatomi saluran akar kompleks.",
                "Berhubungan dengan kelelahan material (fatigue), kebocoran tepi, dan risiko retak dinding koronal lebih tinggi.",
                "Pertimbangkan full-coverage crown (proteksi cusp penuh) dan skrining kebiasaan parafungsi seperti bruxism.",
            )
        if val_str == "Premolar":
            return (
                "Premolar memiliki akar lebih ramping namun tetap menerima beban kunyah lateral cukup signifikan.",
                "Risiko berada di tingkat menengah; sensitif terhadap hilangnya dinding marginal atau ketiadaan ferrule.",
                "Evaluasi sisa dinding koronal dan hindari kontak eksentrik berlebih untuk mencegah retak vertikal.",
            )
        return (
            "Gigi anterior menanggung gaya aksial lebih ringan dibanding gigi posterior.",
            "Profil survival cenderung lebih stabil apabila panduan anterior (anterior guidance) seimbang.",
            "Periksa gaya geser horizontal saat protrusi; pasak fiber dapat menjadi opsi aman bila retensi kurang.",
        )

    if feature == "restoration":
        if val_str == "Crown":
            return (
                "Mahkota penuh menyelubungi seluruh cusp dan dinding gigi pasca saluran akar.",
                "Melindungi dinding koronal dari fraktur dan menekan frekuensi perbaikan ulang dibanding tambalan direk.",
                "Pastikan kerapatan tepi (marginal fit) optimal untuk mencegah karies sekunder jangka panjang.",
            )
        return (
            "Restorasi komposit direk bergantung penuh pada integritas ikatan adhesif pada permukaan oklusal luas.",
            "Lebih rentan terhadap chipping, keausan, atau kebocoran tepi sehingga menurunkan Success Rate.",
            "Wajib terapkan isolasi ketat (rubber dam) dan jadwalkan evaluasi pemolesan/tepi tiap 6 bulan.",
        )

    if feature == "dentist_experience":
        if val_str == "Student":
            return (
                "Operator tahap pendidikan memiliki variasi lebih tinggi pada isolasi kelembapan dan penyesuaian oklusi.",
                "Berhubungan dengan risiko kegagalan teknis dini yang menurunkan Success Rate.",
                "Lakukan supervisi ketat pada tahap adhesif, adaptasi tepi, dan verifikasi oklusi akhir.",
            )
        if val_str == "Experienced":
            return (
                "Operator berpengalaman menjaga konsistensi preparasi, kontrol kelembapan, dan oklusi.",
                "Menekan kegagalan teknis awal sehingga kurva Success Rate lebih stabil.",
                "Aspek teknis sudah baik; fokus tindak lanjut diarahkan pada pemeliharaan jaringan periodontal pasien.",
            )
        return (
            "Pengalaman operator tingkat menengah memberi standar klinis stabil dengan risiko teknis moderat.",
            "Performa restorasi sangat bergantung pada kepatuhan protokol isolasi dan sementasi.",
            "Gunakan checklist protokol adhesif standar dan verifikasi radiografis pasca-sementasi.",
        )

    if feature == "post":
        if val_str == "Post_Free":
            return (
                "Restorasi tanpa pasak intraradikular bergantung pada retensi adhesif di kamar pulpa.",
                "Berisiko debonding lebih dini bila kehilangan struktur koronal luas tanpa dukungan ferrule.",
                "Tepat jika sisa dinding koronal memadai (≥ 2 dinding); bila struktur tipis, evaluasi kebutuhan pasak fiber.",
            )
        if val_str == "Glass_Fibre":
            return (
                "Modulus elastisitas pasak fiber mendekati dentin alami sehingga meredam stres pada akar.",
                "Bila gagal, umumnya bersifat repairable (debonding) dibanding fraktur akar katastropik.",
                "Pastikan saluran pasak bebas kontaminasi kelembapan saat aplikasi semen resin adhesif.",
            )
        return (
            "Pasak logam memberi retensi mekanis kaku yang kuat pada inti restorasi.",
            "Tahan terhadap lepasnya mahkota, namun kekakuan tinggi berisiko memicu stres akar bila ferrule tidak memadai.",
            "Verifikasi rasio panjang pasak ideal dan kecukupan ferrule agar tekanan tidak menumpuk di ujung pasak.",
        )

    if feature == "tooth_location":
        if val_str == "Mandibular":
            return (
                "Rahang bawah memiliki kepadatan tulang kortikal lebih tinggi dengan konsentrasi beban oklusal vertikal.",
                "Sedikit menaikkan risiko kelelahan struktur pada gigi posterior bawah.",
                "Periksa keseimbangan kontak oklusal sentrik dan lateral agar tidak terjadi beban prematur.",
            )
        return (
            "Tulang rahang atas lebih elastis (trabekular) dalam meredam gaya kunyah.",
            "Kontribusi risiko lokasi rahang atas cenderung netral hingga sedikit protektif.",
            "Fokuskan perhatian klinis pada kecukupan ferrule dan desain restorasi koronal.",
        )

    if feature == "sex":
        return (
            "Variabel demografi yang berkaitan dengan variasi rata-rata gaya gigit dan kebiasaan kontrol berkala.",
            "Digunakan model untuk penyesuaian kalibrasi sekaligus dimensi audit keadilan (fairness).",
            "Pastikan standar edukasi kontrol rutin diberikan merata tanpa bias gender.",
        )

    if feature == "country":
        return (
            "Mewakili variasi protokol pusat klinik, fasilitas, dan interval pemantauan antar lokasi kohort.",
            "Menangkap variasi lingkungan layanan serta menjadi acuan utama audit fairness lintas populasi.",
            "Wajib dilakukan validasi eksternal/kalibrasi ulang jika model diterapkan pada populasi rumah sakit baru.",
        )

    return (
        f"Variabel klinis '{fmt_label(value)}' berkontribusi pada estimasi risiko berdasarkan pola kohort.",
        "Besar asosiasinya terukur dari pergeseran risiko gagal 10 tahun pada model.",
        "Pertimbangkan bersama evaluasi klinis dan radiografis menyeluruh.",
    )


# ==========================================================
# 4. PLOTLY CHARTS (DENGAN PITA 95% CI)
# ==========================================================
def base_layout(x_title="", y_title="", height=340):
    return dict(
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11.5, color="#334155")),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            tickfont=dict(size=11, color="#475569"),
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=11.5, color="#334155")),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            tickfont=dict(size=11, color="#475569"),
            zeroline=False,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#0F172A"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A", size=12)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(size=11, color="#0F172A"), bgcolor="rgba(255,255,255,0)"
        ),
        margin=dict(l=10, r=14, t=40, b=16),
        height=height,
    )


def build_survival_plotly(curves_dict, ci_dict=None, t_grid=None, show_ci=True, y_label="Probabilitas Bertahan", invert_risk=False, height=340):
    fig = go.Figure()

    for i, (opt_label, fn) in enumerate(curves_dict.items()):
        color = PALETTE[i % len(PALETTE)]
        x_vals = np.concatenate([[0.0], fn.x])
        y_raw = np.concatenate([[1.0], fn.y])
        y_vals = (1.0 - y_raw) * 100.0 if invert_risk else y_raw * 100.0

        # Pita ketidakpastian 95% CI (Cluster-Bootstrap Ensemble)
        if show_ci and ci_dict and opt_label in ci_dict and ci_dict[opt_label] is not None and t_grid is not None:
            lo_s, hi_s = ci_dict[opt_label]
            if invert_risk:
                y_lo, y_hi = (1.0 - hi_s) * 100.0, (1.0 - lo_s) * 100.0
            else:
                y_lo, y_hi = lo_s * 100.0, hi_s * 100.0

            fig.add_trace(
                go.Scatter(
                    x=t_grid, y=y_hi, mode="lines",
                    line=dict(width=0), showlegend=False, hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=t_grid, y=y_lo, mode="lines",
                    line=dict(width=0), fill="tonexty",
                    fillcolor=hex_to_rgba(color, 0.14),
                    name=f"95% CI ({opt_label})",
                    showlegend=False, hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=x_vals, y=y_vals, mode="lines",
                name=opt_label,
                line=dict(shape="hv", width=2.8, color=color),
                hovertemplate=f"<b>{opt_label}</b>: %{{y:.1f}}%<extra></extra>",
            )
        )

    for milestone in [5, 10]:
        fig.add_vline(
            x=milestone, line_dash="dot", line_color="#94A3B8", line_width=1.2,
            annotation_text=f"Thn {milestone}", annotation_position="top right",
            annotation_font=dict(size=10, color="#64748B"),
        )

    layout = base_layout(x_title="Waktu Pemantauan (Tahun)", y_title=f"{y_label} (%)", height=height)
    layout["yaxis"]["range"] = [0, 104]
    layout["yaxis"]["ticksuffix"] = "%"
    layout["xaxis"]["hoverformat"] = ".1f"
    fig.update_layout(**layout)
    return fig


def build_advantage_gap_chart(surv_curves, succ_curves, best_label, worst_label, height=340):
    grid = np.linspace(0.0, 15.0, 61)
    gap_surv = [(safe_prob(surv_curves[best_label], t) - safe_prob(surv_curves[worst_label], t)) * 100.0 for t in grid]
    gap_succ = [(safe_prob(succ_curves[best_label], t) - safe_prob(succ_curves[worst_label], t)) * 100.0 for t in grid]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grid, y=gap_surv, mode="lines",
            name="Δ Keunggulan Survival",
            line=dict(width=2.6, color="#0F766E"),
            fill="tozeroy", fillcolor="rgba(15, 118, 110, 0.11)",
            hovertemplate="Δ Survival: %{y:+.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid, y=gap_succ, mode="lines",
            name="Δ Keunggulan Success",
            line=dict(width=2.6, color="#1D4ED8", dash="dash"),
            hovertemplate="Δ Success: %{y:+.1f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1)

    layout = base_layout(x_title="Waktu Pemantauan (Tahun)", y_title="Selisih Keunggulan (%)", height=height)
    layout["yaxis"]["ticksuffix"] = "%"
    fig.update_layout(**layout)
    return fig


def build_milestone_bar(surv_curves, succ_curves, selected_option, height=300):
    years = [1, 5, 10, 15]
    x_labels = [f"Tahun ke-{y}" for y in years]
    s_vals = [safe_prob(surv_curves[selected_option], float(y)) * 100.0 for y in years]
    c_vals = [safe_prob(succ_curves[selected_option], float(y)) * 100.0 for y in years]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Survival Rate (Bertahan)",
            x=x_labels, y=s_vals, marker_color="#0F766E",
            text=[f"{v:.1f}%" for v in s_vals], textposition="outside",
            textfont=dict(size=10.5, color="#0F172A"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Success Rate (Bebas Perbaikan)",
            x=x_labels, y=c_vals, marker_color="#1D4ED8",
            text=[f"{v:.1f}%" for v in c_vals], textposition="outside",
            textfont=dict(size=10.5, color="#0F172A"),
        )
    )
    layout = base_layout(x_title="Horizon Evaluasi", y_title="Probabilitas (%)", height=height)
    layout["barmode"] = "group"
    layout["yaxis"]["range"] = [0, 116]
    layout["yaxis"]["ticksuffix"] = "%"
    fig.update_layout(**layout)
    return fig


def build_tornado_chart(drivers_df, title_suffix="Survival"):
    df_plot = drivers_df.head(8).iloc[::-1].copy()
    labels = [f"{fmt_label(r['feature'])} ({fmt_label(r['value'])})" for _, r in df_plot.iterrows()]
    vals = df_plot["delta_fail_pct"].values
    colors = ["#DC2626" if v > 0.2 else ("#0F766E" if v < -0.2 else "#94A3B8") for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals, y=labels, orientation="h", marker_color=colors,
            text=[f"{v:+.1f}%" for v in vals], textposition="outside",
            textfont=dict(size=11, color="#0F172A"),
            hovertemplate="<b>%{y}</b><br>Δ Risiko Gagal Thn-10: %{x:+.2f}%<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#475569", line_width=1.2)

    max_abs = max(5.0, float(np.max(np.abs(vals))) * 1.32)
    layout = base_layout(
        x_title=f"Δ Risiko Gagal {title_suffix} Tahun ke-10 vs Rata-rata Kohort (%)",
        y_title="",
        height=340,
    )
    layout["xaxis"]["range"] = [-max_abs, max_abs]
    layout["xaxis"]["ticksuffix"] = "%"
    layout["hovermode"] = "closest"
    layout["margin"] = dict(l=12, r=28, t=22, b=24)
    fig.update_layout(**layout)
    return fig


def render_clean_html_table(df_in):
    headers = "".join([f"<th>{col}</th>" for col in df_in.columns])
    rows = []
    for _, r in df_in.iterrows():
        cells = "".join([f"<td>{r[col]}</td>" for col in df_in.columns])
        rows.append(f"<tr>{cells}</tr>")
    return f"<div class='table-wrap'><table class='clean-table'><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


# ==========================================================
# 5. LOAD ASSETS & SIDEBAR (2 MODE SIMULASI)
# ==========================================================
schema, surv_model, succ_model, ci_surv_models, ci_succ_models, model_meta, bg_df = load_assets()

st.sidebar.markdown("### Konfigurasi Pasien")
st.sidebar.caption("Pilih mode komparasi untuk menguji satu faktor atau membandingkan dua skenario perawatan penuh secara bebas.")

sim_mode = st.sidebar.radio(
    "Mode Komparasi",
    options=["Variabel Tunggal (What-If)", "Skenario A vs B (Custom Bebas)"],
    index=0,
)

has_ci_models = len(ci_surv_models) >= 5 and len(ci_succ_models) >= 5
show_ci_band = st.sidebar.checkbox(
    "Tampilkan Pita Ketidakpastian (95% CI)",
    value=has_ci_models,
    disabled=not has_ci_models,
)
if not has_ci_models:
    st.sidebar.caption("Jalankan ulang `python run_pipeline.py` untuk mengaktifkan pita 95% CI.")

st.sidebar.divider()

num_keys = list(schema["num_cols"].keys())
cat_keys = list(schema["cat_cols"].keys())
scenarios = {}  # label -> dict profil lengkap

if sim_mode == "Variabel Tunggal (What-If)":
    all_compare_keys = cat_keys + num_keys
    default_cmp = "restoration" if "restoration" in all_compare_keys else all_compare_keys[0]

    compare_col = st.sidebar.selectbox(
        "Bandingkan Opsi Berdasarkan",
        options=all_compare_keys,
        index=all_compare_keys.index(default_cmp),
        format_func=fmt_label,
    )
    mode_badge_text = f"What-If: {fmt_label(compare_col)}"

    base_profile = {}
    st.sidebar.markdown("**Parameter Tetap Pasien**")

    for col in num_keys:
        if col == compare_col:
            continue
        stats = schema["num_cols"][col]
        base_profile[col] = st.sidebar.slider(
            fmt_label(col), int(stats["min"]), int(stats["max"]), int(stats["median"]), key=f"single_{col}"
        )

    for col in cat_keys:
        if col == compare_col:
            continue
        base_profile[col] = st.sidebar.selectbox(
            fmt_label(col), schema["cat_cols"][col], format_func=fmt_label, key=f"single_{col}"
        )

    if compare_col in num_keys:
        stats = schema["num_cols"][compare_col]
        lo_v, mid_v, hi_v = int(stats["min"] + 0.18 * (stats["max"] - stats["min"])), int(stats["median"]), int(stats["min"] + 0.82 * (stats["max"] - stats["min"]))
        for v in sorted(set([lo_v, mid_v, hi_v])):
            p = dict(base_profile)
            p[compare_col] = v
            scenarios[f"{fmt_label(compare_col)} {v}"] = p
    else:
        for opt in schema["cat_cols"][compare_col]:
            p = dict(base_profile)
            p[compare_col] = opt
            scenarios[fmt_label(opt)] = p

else:
    mode_badge_text = "Head-to-Head: Skenario A vs B"
    compare_col = "Skenario Custom"

    def build_custom_profile(prefix, default_shift=0):
        prof = {}
        for col in num_keys:
            stats = schema["num_cols"][col]
            default_val = int(np.clip(stats["median"] + default_shift * 12, stats["min"], stats["max"]))
            prof[col] = st.slider(
                fmt_label(col), int(stats["min"]), int(stats["max"]), default_val, key=f"{prefix}_{col}"
            )
        for col in cat_keys:
            opts = schema["cat_cols"][col]
            idx_def = min(default_shift, len(opts) - 1) if col in ["restoration", "ferrule", "post"] else 0
            prof[col] = st.selectbox(
                fmt_label(col), opts, index=idx_def, format_func=fmt_label, key=f"{prefix}_{col}"
            )
        return prof

    with st.sidebar.expander("Skenario A (Standar / Rencana 1)", expanded=True):
        scenarios["Skenario A"] = build_custom_profile("sc_a", default_shift=0)

    with st.sidebar.expander("Skenario B (Alternatif / Rencana 2)", expanded=True):
        scenarios["Skenario B"] = build_custom_profile("sc_b", default_shift=1)


# ==========================================================
# 6. PREDIKSI, 95% CI BAND & METRIK UTAMA
# ==========================================================
t_grid_ci = np.linspace(0.0, 15.0, 61)
surv_curves, succ_curves = {}, {}
surv_ci_map, succ_ci_map = {}, {}
option_metrics = []

for label, prof in scenarios.items():
    X_in = pd.DataFrame([prof])
    fn_surv = surv_model.predict_survival_function(X_in)[0]
    fn_succ = succ_model.predict_survival_function(X_in)[0]

    surv_curves[label] = fn_surv
    succ_curves[label] = fn_succ

    ci_s = compute_ci_band(ci_surv_models, X_in, t_grid_ci) if has_ci_models else None
    ci_c = compute_ci_band(ci_succ_models, X_in, t_grid_ci) if has_ci_models else None
    surv_ci_map[label] = ci_s
    succ_ci_map[label] = ci_c

    s10_lo, s10_hi = ci_at_year(ci_s, t_grid_ci, 10.0)
    c10_lo, c10_hi = ci_at_year(ci_c, t_grid_ci, 10.0)

    option_metrics.append({
        "Opsi": label,
        "Surv_1": safe_prob(fn_surv, 1.0),
        "Surv_5": safe_prob(fn_surv, 5.0),
        "Surv_10": safe_prob(fn_surv, 10.0),
        "Surv_10_Lo": s10_lo,
        "Surv_10_Hi": s10_hi,
        "Surv_15": safe_prob(fn_surv, 15.0),
        "Succ_1": safe_prob(fn_succ, 1.0),
        "Succ_5": safe_prob(fn_succ, 5.0),
        "Succ_10": safe_prob(fn_succ, 10.0),
        "Succ_10_Lo": c10_lo,
        "Succ_10_Hi": c10_hi,
        "Succ_15": safe_prob(fn_succ, 15.0),
        "RMST_Surv_15": compute_rmst(fn_surv, 15.0),
        "RMST_Succ_15": compute_rmst(fn_succ, 15.0),
    })

metrics_df = pd.DataFrame(option_metrics).sort_values("Surv_10", ascending=False).reset_index(drop=True)
best_opt = metrics_df.iloc[0]
worst_opt = metrics_df.iloc[-1]

gap_surv_10 = (best_opt["Surv_10"] - worst_opt["Surv_10"]) * 100.0
gap_succ_10 = (best_opt["Succ_10"] - worst_opt["Succ_10"]) * 100.0
gap_rmst = best_opt["RMST_Surv_15"] - worst_opt["RMST_Surv_15"]
reintervention_gap_10 = max(0.0, (best_opt["Surv_10"] - best_opt["Succ_10"]) * 100.0)

if best_opt["Surv_10"] >= 0.85:
    risk_tier, tier_badge = "Risiko Rendah", "badge-safe"
elif best_opt["Surv_10"] >= 0.70:
    risk_tier, tier_badge = "Risiko Moderat", "badge-warn"
else:
    risk_tier, tier_badge = "Risiko Tinggi", "badge-risk"

ci_surv_txt = f"95% CI: {best_opt['Surv_10_Lo']:.1%}–{best_opt['Surv_10_Hi']:.1%}" if pd.notna(best_opt["Surv_10_Lo"]) else f"Terendah: {worst_opt['Surv_10']:.1%}"
ci_succ_txt = f"95% CI: {best_opt['Succ_10_Lo']:.1%}–{best_opt['Succ_10_Hi']:.1%}" if pd.notna(best_opt["Succ_10_Lo"]) else f"Unggul +{gap_succ_10:.1f}%"


# ==========================================================
# 7. TOP HEADER & KPI STRIP
# ==========================================================
st.markdown(
    f"""
    <div class="app-header">
        <div>
            <div class="app-eyebrow">Clinical Prognostic AI &bull; ML Survival Analysis (TRIPOD+AI Ready)</div>
            <h1 class="app-title">ETT Restoration Longevity Simulator</h1>
            <div class="app-subtitle">
                Prediksi kurva Survival &amp; Success Rate restorasi gigi pasca saluran akar dengan pita ketidakpastian 95% CI dan interpretasi klinis.
            </div>
        </div>
        <div class="status-pill">{mode_badge_text}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Opsi Paling Optimal</div>
            <div class="kpi-value">{best_opt['Opsi']}</div>
            <div class="kpi-sub">Unggul <span class="delta-pos">+{gap_surv_10:.1f}%</span> Survival Thn-10 vs {worst_opt['Opsi']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Survival Rate (Tahun ke-10)</div>
            <div class="kpi-value">{best_opt['Surv_10']:.1%}</div>
            <div class="kpi-sub">{ci_surv_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Success Rate (Tahun ke-10)</div>
            <div class="kpi-value">{best_opt['Succ_10']:.1%}</div>
            <div class="kpi-sub">{ci_succ_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Rata-rata Umur Fungsional (15 Thn)</div>
            <div class="kpi-value">{best_opt['RMST_Surv_15']:.1f} Thn</div>
            <div class="kpi-sub"><span class="badge {tier_badge}">{risk_tier}</span> &nbsp;(+{gap_rmst:.1f} thn vs {worst_opt['Opsi']})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1.05rem;'></div>", unsafe_allow_html=True)


# ==========================================================
# 8. CUSTOM NAVIGATION BAR
# ==========================================================
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "sim"

nav1, nav2, nav3 = st.columns(3, gap="small")
with nav1:
    if st.button(
        "1. Simulasi & Insight Prognostik",
        type="primary" if st.session_state.active_tab == "sim" else "secondary",
        use_container_width=True,
        key="nav_sim",
    ):
        st.session_state.active_tab = "sim"
        st.rerun()
with nav2:
    if st.button(
        "2. Atribusi Risiko & Rasional Klinis",
        type="primary" if st.session_state.active_tab == "cause" else "secondary",
        use_container_width=True,
        key="nav_cause",
    ):
        st.session_state.active_tab = "cause"
        st.rerun()
with nav3:
    if st.button(
        "3. Validasi Model, Kalibrasi & Grafik",
        type="primary" if st.session_state.active_tab == "valid" else "secondary",
        use_container_width=True,
        key="nav_valid",
    ):
        st.session_state.active_tab = "valid"
        st.rerun()

st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)


# ----------------------------------------------------------
# HALAMAN 1: SIMULASI & INSIGHT PROGNOSTIK
# ----------------------------------------------------------
if st.session_state.active_tab == "sim":
    best_profile = scenarios[best_opt["Opsi"]]
    best_surv_drivers = compute_local_drivers(surv_model, best_profile, bg_df, horizon=10.0)

    top_risk_row = best_surv_drivers[best_surv_drivers["delta_fail_pct"] > 0.25].head(1)
    if not top_risk_row.empty:
        r0 = top_risk_row.iloc[0]
        _, _, main_mitigation_insight = get_clinical_cause_effect_insight(r0["feature"], r0["value"])
        main_risk_title = f"{fmt_label(r0['feature'])}: {fmt_label(r0['value'])} ({r0['delta_fail_pct']:+.1f}%)"
    else:
        main_risk_title = "Profil Risiko Terkendali"
        main_mitigation_insight = "Tidak ada faktor pemicu risiko dominan pada profil ini. Pertahankan kontrol rutin tahunan."

    i1, i2, i3 = st.columns(3, gap="medium")
    with i1:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-tag">Insight 1 &bull; Rekomendasi Prognostik</div>
                <div class="insight-headline">{best_opt['Opsi']} Memberi Ketahanan Tertinggi</div>
                <p class="insight-body">
                    Estimasi Survival 10 tahun mencapai <b>{best_opt['Surv_10']:.1%}</b> dengan tambahan ekspektasi umur fungsional
                    <b>+{gap_rmst:.1f} tahun</b> dan keunggulan bebas perbaikan <b>+{gap_succ_10:.1f}%</b> dibanding {worst_opt['Opsi']}.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            f"""
            <div class="insight-card info">
                <div class="insight-tag">Insight 2 &bull; Celah Intervensi Ulang</div>
                <div class="insight-headline">Potensi Reparasi Minor: {reintervention_gap_10:.1f}%</div>
                <p class="insight-body">
                    Selisih <b>{reintervention_gap_10:.1f}%</b> antara Survival ({best_opt['Surv_10']:.1%}) dan Success ({best_opt['Succ_10']:.1%})
                    menunjukkan sebagian kegagalan bersifat bisa diperbaiki tanpa mencabut gigi, sehingga jadwal kontrol berkala tetap penting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i3:
        st.markdown(
            f"""
            <div class="insight-card warn">
                <div class="insight-tag">Insight 3 &bull; Fokus Mitigasi Risiko</div>
                <div class="insight-headline">{main_risk_title}</div>
                <p class="insight-body">{main_mitigation_insight}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown(f"<p class='section-title'>Kurva Survival Rate — {mode_badge_text}</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Probabilitas gigi/restorasi bertahan fungsional beserta pita ketidakpastian 95% CI.</p>", unsafe_allow_html=True)
            st.plotly_chart(
                build_survival_plotly(surv_curves, surv_ci_map, t_grid_ci, show_ci_band, "Survival Rate", invert_risk=False),
                use_container_width=True,
            )

    with c2:
        with st.container(border=True):
            st.markdown(f"<p class='section-title'>Kurva Success Rate — {mode_badge_text}</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Probabilitas restorasi bebas perbaikan ulang beserta pita ketidakpastian 95% CI.</p>", unsafe_allow_html=True)
            st.plotly_chart(
                build_survival_plotly(succ_curves, succ_ci_map, t_grid_ci, show_ci_band, "Success Rate", invert_risk=False),
                use_container_width=True,
            )

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown("<p class='section-title'>Akumulasi Risiko Kegagalan Kumulatif (1 − S(t))</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Kenaikan probabilitas kegagalan total dari tahun ke tahun pada tiap skenario.</p>", unsafe_allow_html=True)
            st.plotly_chart(
                build_survival_plotly(surv_curves, surv_ci_map, t_grid_ci, show_ci_band, "Risiko Gagal Kumulatif", invert_risk=True),
                use_container_width=True,
            )

    with c4:
        with st.container(border=True):
            st.markdown(f"<p class='section-title'>Selisih Keunggulan: {best_opt['Opsi']} vs {worst_opt['Opsi']}</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Memperlihatkan kapan keunggulan opsi optimal mulai melebar secara klinis.</p>", unsafe_allow_html=True)
            st.plotly_chart(build_advantage_gap_chart(surv_curves, succ_curves, best_opt["Opsi"], worst_opt["Opsi"]), use_container_width=True)

    c5, c6 = st.columns([5, 7], gap="medium")
    with c5:
        with st.container(border=True):
            st.markdown(f"<p class='section-title'>Perbandingan Milestone — {best_opt['Opsi']}</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Selisih Survival vs Success pada titik tahun ke-1, 5, 10, dan 15.</p>", unsafe_allow_html=True)
            st.plotly_chart(build_milestone_bar(surv_curves, succ_curves, best_opt["Opsi"], height=300), use_container_width=True)

    with c6:
        with st.container(border=True):
            st.markdown("<p class='section-title'>Matriks Estimasi (95% CI) &amp; Insight Perbandingan</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>RMST menunjukkan ekspektasi rata-rata umur fungsional dalam rentang pemantauan 15 tahun.</p>", unsafe_allow_html=True)

            summary_rows = []
            for idx_r, r in metrics_df.iterrows():
                if idx_r == 0:
                    opt_insight = "<span class='badge badge-safe'>Optimal</span> Ketahanan jangka panjang tertinggi."
                else:
                    diff_s = (best_opt["Surv_10"] - r["Surv_10"]) * 100.0
                    opt_insight = f"<span class='badge badge-warn'>−{diff_s:.1f}% Thn-10</span> Perlu kontrol lebih ketat."
                s10_str = f"<b>{r['Surv_10']:.1%}</b>" + (f"<br><span style='color:#64748B;font-size:0.74rem;'>({r['Surv_10_Lo']:.1%}–{r['Surv_10_Hi']:.1%})</span>" if pd.notna(r["Surv_10_Lo"]) else "")
                c10_str = f"{r['Succ_10']:.1%}" + (f"<br><span style='color:#64748B;font-size:0.74rem;'>({r['Succ_10_Lo']:.1%}–{r['Succ_10_Hi']:.1%})</span>" if pd.notna(r["Succ_10_Lo"]) else "")
                summary_rows.append({
                    "Skenario / Opsi": f"<b>{r['Opsi']}</b>",
                    "Surv 5 Thn": f"{r['Surv_5']:.1%}",
                    "Surv 10 Thn (95% CI)": s10_str,
                    "Succ 10 Thn (95% CI)": c10_str,
                    "RMST (15 Thn)": f"{r['RMST_Surv_15']:.1f} thn",
                    "Insight Singkat": opt_insight,
                })

            st.markdown(render_clean_html_table(pd.DataFrame(summary_rows)), unsafe_allow_html=True)
            st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

            csv_export = metrics_df[["Opsi", "Surv_1", "Surv_5", "Surv_10", "Surv_15", "Succ_10", "RMST_Surv_15"]].round(4)
            st.download_button(
                label="Unduh Ringkasan Simulasi (.csv)",
                data=csv_export.to_csv(index=False).encode("utf-8"),
                file_name="simulasi_ett_prognostik.csv",
                mime="text/csv",
            )


# ----------------------------------------------------------
# HALAMAN 2: ATRIBUSI RISIKO & RASIONAL KLINIS (ANTI-KLAIM KAUSAL)
# ----------------------------------------------------------
elif st.session_state.active_tab == "cause":
    st.markdown(
        """
        <div class="method-note">
            <b>Catatan Metodologis (Korelasi vs Kausalitas):</b> Grafik di bawah mengukur <b>atribusi prediktif lokal</b>
            (pergeseran risiko gagal 10 tahun berdasarkan pola data kohort historis), sedangkan kolom Rasional &amp; Aksi Klinis
            berisi sintesis literatur biomekanika kedokteran gigi. Hasil model observasional tidak otomatis membuktikan hubungan sebab-akibat langsung
            dan tetap memerlukan verifikasi klinis-radiografis dokter.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_sel, col_tgt = st.columns([2, 2], gap="medium")
    with col_sel:
        inspect_label = st.selectbox(
            "Bedah Atribusi Risiko untuk Skenario / Opsi",
            options=metrics_df["Opsi"].tolist(),
            index=0,
        )
    with col_tgt:
        inspect_target = st.radio(
            "Fokus Analisis Risiko",
            options=["Survival Rate (Gagal Total)", "Success Rate (Intervensi Ulang)"],
            horizontal=True,
        )

    inspect_profile = scenarios[inspect_label]
    active_model = surv_model if "Survival" in inspect_target else succ_model
    active_short = "Survival" if "Survival" in inspect_target else "Success"
    drivers_df = compute_local_drivers(active_model, inspect_profile, bg_df, horizon=10.0)

    top_risk = drivers_df[drivers_df["delta_fail_pct"] > 0.25].head(2)
    top_safe = drivers_df[drivers_df["delta_fail_pct"] < -0.25].head(2)
    risk_names = ", ".join([f"<b>{fmt_label(r['feature'])} ({fmt_label(r['value'])})</b>" for _, r in top_risk.iterrows()]) or "tidak ada pendorong risiko dominan"
    safe_names = ", ".join([f"<b>{fmt_label(r['feature'])} ({fmt_label(r['value'])})</b>" for _, r in top_safe.iterrows()]) or "tidak ada faktor protektif menonjol"

    st.markdown(
        f"""
        <div class="reason-box">
            <h4>Ringkasan Atribusi Risiko — {inspect_label} ({active_short})</h4>
            <p>
                Pada profil <b>{inspect_label}</b>, variabel yang paling berasosiasi dengan kenaikan risiko kegagalan <b>{active_short}</b>
                adalah {risk_names}, sedangkan faktor yang paling menekan risiko adalah {safe_names}.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(f"<p class='section-title'>Atribusi Variabel Individu terhadap Risiko Gagal 10 Tahun ({active_short})</p>", unsafe_allow_html=True)
        st.markdown("<p class='section-desc'>Batang merah (+) menaikkan prediksi risiko gagal dibanding rata-rata kohort; batang hijau (−) bersifat protektif.</p>", unsafe_allow_html=True)
        st.plotly_chart(build_tornado_chart(drivers_df, title_suffix=active_short), use_container_width=True)

    with st.container(border=True):
        st.markdown("<p class='section-title'>Matriks Atribusi Model, Rasional Klinis &amp; Insight Mitigasi</p>", unsafe_allow_html=True)
        st.markdown("<p class='section-desc'>Memisahkan secara transparan antara dampak kuantitatif model AI dan rasional biomekanika dari literatur klinis.</p>", unsafe_allow_html=True)

        ce_rows = []
        for _, r in drivers_df.iterrows():
            feat, val, delta = r["feature"], r["value"], r["delta_fail_pct"]
            cause_txt, effect_txt, insight_txt = get_clinical_cause_effect_insight(feat, val)

            if delta > 0.35:
                badge_html = f"<span class='badge badge-risk'>▲ Risiko {delta:+.1f}%</span>"
            elif delta < -0.35:
                badge_html = f"<span class='badge badge-safe'>▼ Protektif {delta:+.1f}%</span>"
            else:
                badge_html = f"<span class='badge badge-neutral'>● Netral {delta:+.1f}%</span>"

            ce_rows.append({
                "Variabel & Input": f"<b>{fmt_label(feat)}</b><br><span style='color:#64748B;font-size:0.76rem;'>{fmt_label(val)}</span>",
                "Atribusi Model (10 Thn)": badge_html,
                "Rasional Biomekanika (Literatur)": cause_txt,
                "Implikasi terhadap Umur Restorasi": effect_txt,
                "Insight & Aksi Klinis": f"<div class='insight-cell'>{insight_txt}</div>",
            })

        st.markdown(render_clean_html_table(pd.DataFrame(ce_rows)), unsafe_allow_html=True)


# ----------------------------------------------------------
# HALAMAN 3: VALIDASI MODEL, KALIBRASI & GALERI 300 DPI
# ----------------------------------------------------------
else:
    if os.path.exists(TABLE_PATH):
        xls = pd.ExcelFile(TABLE_PATH)
        comp_df = pd.read_excel(xls, sheet_name="Model_Comparison")
        fair_df = pd.read_excel(xls, sheet_name="Fairness_Audit")

        comp_display = []
        for _, r in comp_df.iterrows():
            auc_raw = float(r.get("Mean_AUC_Raw", 0))
            is_winner = str(r.get("Selected_By_CV", "")).strip() == "YES"
            if auc_raw < 0.3:
                m_insight = "<span class='badge badge-warn'>Perlu Re-run</span> Jalankan run_pipeline.py terbaru."
            elif is_winner:
                m_insight = "<span class='badge badge-safe'>Pemenang CV</span> Dipilih murni di CV (anti-leakage)."
            elif auc_raw >= 0.80:
                m_insight = "<span class='badge badge-safe'>Kuat</span> Konsisten di Test Set."
            else:
                m_insight = "<span class='badge badge-neutral'>Pembanding</span> Layak sebagai benchmark."

            brier_val = "N/A (Ranking-only)" if pd.isna(r["Brier_Score_95CI"]) else r["Brier_Score_95CI"]
            cv_val = f"{r['CV_C_index']:.4f}" if "CV_C_index" in r and pd.notna(r["CV_C_index"]) else "-"

            comp_display.append({
                "Target": f"<b>{r['Target']}</b>",
                "Model": f"<b>{r['Model']}</b>" if is_winner else r["Model"],
                "CV C-index (Seleksi)": cv_val,
                "Test AUC (95% CI)": r["Time_Dep_AUC_95CI"],
                "Test C-index (95% CI)": r["C_index_95CI"],
                "Test Brier (95% CI)": brier_val,
                "Insight Evaluasi": m_insight,
            })

        with st.container(border=True):
            st.markdown("<p class='section-title'>Benchmark Performa Model (Seleksi CV &amp; Uji Test Set — Cluster Bootstrap 95% CI)</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Pemenang dipilih murni berdasarkan skor GroupKFold CV di data latih; Test Set 30% murni untuk evaluasi tak bias.</p>", unsafe_allow_html=True)
            st.markdown(render_clean_html_table(pd.DataFrame(comp_display)), unsafe_allow_html=True)

        if "Calibration_Check" in xls.sheet_names:
            cal_df = pd.read_excel(xls, sheet_name="Calibration_Check")
            cal_rows = []
            for _, r in cal_df.iterrows():
                err = float(r["Abs_Error"])
                c_badge = "<span class='badge badge-safe'>Terkalibrasi Baik</span>" if err <= 0.05 else (
                    "<span class='badge badge-neutral'>Cukup Baik</span>" if err <= 0.10 else "<span class='badge badge-warn'>Perlu Kalibrasi</span>"
                )
                cal_rows.append({
                    "Target": f"<b>{r['Target']}</b>",
                    "Model": r["Model"],
                    "Horizon": f"Tahun ke-{int(r['Horizon_Yr'])}",
                    "Kuartil Risiko": f"{r['Risk_Quartile']} (n={int(r['N_Samples'])})",
                    "Prediksi Model": f"{r['Expected_Surv']:.1%}",
                    "Aktual (Kaplan-Meier)": f"{r['Observed_KM_Surv']:.1%}",
                    "Error Absolut": f"{err:.1%}",
                    "Insight Kalibrasi": c_badge,
                })
            with st.container(border=True):
                st.markdown("<p class='section-title'>Uji Kalibrasi Kuantitatif (Expected vs Observed Kaplan-Meier)</p>", unsafe_allow_html=True)
                st.markdown("<p class='section-desc'>Menguji kejujuran probabilitas prediksi model dibandingkan angka bertahan aktual pada tiap kuartil risiko.</p>", unsafe_allow_html=True)
                st.markdown(render_clean_html_table(pd.DataFrame(cal_rows)), unsafe_allow_html=True)

        fair_display = []
        for (tgt, subg), grp in fair_df.groupby(["Target", "Subgrup"], sort=False):
            gap = grp["C_index"].max() - grp["C_index"].min()
            for _, r in grp.iterrows():
                if gap < 0.03:
                    f_insight = f"<span class='badge badge-safe'>Adil / Seimbang</span> Gap subgrup {gap:.3f} (&lt;0.03)."
                else:
                    f_insight = f"<span class='badge badge-warn'>Ada Disparitas</span> Gap subgrup {gap:.3f}; bahas di limitasi."
                n_rest = int(r["N_Restorations"]) if "N_Restorations" in r else int(r.get("N_Test", 0))
                n_pat_str = f" ({int(r['N_Patients'])} pat)" if "N_Patients" in r else ""
                fair_display.append({
                    "Target": f"<b>{r['Target']}</b>",
                    "Subgrup": fmt_label(r["Subgrup"]),
                    "Kategori": r["Kategori"],
                    "Sampel Test": f"{n_rest}{n_pat_str}",
                    "C-index (Cluster 95% CI)": r["C_index_95CI"],
                    "Insight Fairness": f_insight,
                })

        with st.container(border=True):
            st.markdown("<p class='section-title'>Audit Fairness Lintas Subgrup (Patient-Level Cluster Bootstrap)</p>", unsafe_allow_html=True)
            st.markdown("<p class='section-desc'>Menguji kesetaraan daya diskriminasi model lintas gender dan lokasi pusat klinik.</p>", unsafe_allow_html=True)
            st.markdown(render_clean_html_table(pd.DataFrame(fair_display)), unsafe_allow_html=True)
    else:
        st.info("File evaluasi Excel belum ditemukan. Jalankan `python run_pipeline.py` terlebih dahulu.")

    if os.path.exists(FIG_DIR):
        with st.container(border=True):
            st.markdown("<p class='section-title'>Galeri Grafik Publikasi Ilmiah (300 DPI)</p>", unsafe_allow_html=True)
            gal_target = st.radio("Pilih Jalur Target Grafik", ["survival", "success"], horizontal=True, format_func=str.upper)

            fig_specs = [
                (f"01_auc_brier_{gal_target}.png", "Time-Dependent AUC & Brier Score"),
                (f"02_stratification_calibration_{gal_target}.png", "Stratifikasi Risiko (Log-Rank) & Calibration Plot"),
                (f"03_shap_{gal_target}.png", "Global SHAP Feature Importance"),
                (f"04_fairness_{gal_target}.png", "Fairness Audit (Cluster Bootstrap 95% CI)"),
            ]
            g1, g2 = st.columns(2, gap="medium")
            for idx, (fname, caption) in enumerate(fig_specs):
                fpath = os.path.join(FIG_DIR, fname)
                with (g1 if idx % 2 == 0 else g2):
                    if os.path.exists(fpath):
                        st.image(fpath, caption=caption, use_container_width=True)

st.markdown(
    "<div style='margin-top:1.5rem; font-size:0.76rem; color:#64748B; text-align:center;'>"
    "Clinical Decision Support Prototype &mdash; Untuk riset akademik dan pendukung keputusan klinis berbasis data observasional. "
    "Keputusan perawatan akhir tetap mengacu pada evaluasi klinis dan radiografis dokter gigi."
    "</div>",
    unsafe_allow_html=True,
)