# ==============================================================================
# APP2.PY - DESPLIEGUE DE MODELOS DE REGRESIÓN Y CLASIFICACIÓN
# Laboratorio 6 - Analítica de Datos
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path
from datetime import date, timedelta
from streamlit_option_menu import option_menu


# ==============================================================================
# 1. CONFIGURACIÓN GENERAL DE LA APLICACIÓN
# ==============================================================================

st.set_page_config(
    page_title="Analytics Division | Dunphy & Goodman",
    page_icon="reports/figures/neural.jpg",
    layout="wide"
)


# ==============================================================================
# 1.1 FUNCIÓN SEGURA PARA RENDERIZAR HTML
# ==============================================================================

def render_html(html: str):
    """
    Renderiza HTML evitando que Streamlit lo interprete como bloque de código.

    La clave está en eliminar la indentación y convertir el bloque en una sola
    línea. Así evitamos las ventanas negras que aparecen cuando Markdown detecta
    líneas indentadas como código.
    """
    cleaned_html = " ".join(line.strip() for line in html.strip().splitlines())
    st.markdown(cleaned_html, unsafe_allow_html=True)


# ==============================================================================
# 1.2 ESTILOS PERSONALIZADOS
# ==============================================================================

def aplicar_estilos():
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

        :root {
            --bg-base: #0B0F19;
            --bg-elevated: rgba(17, 25, 40, 0.78);
            --bg-elevated-2: rgba(15, 23, 42, 0.88);
            --bg-soft: rgba(255, 255, 255, 0.045);
            --text-primary: #F8FAFC;
            --text-secondary: #CBD5E1;
            --text-muted: #94A3B8;
            --border-subtle: rgba(255, 255, 255, 0.09);
            --border-strong: rgba(255, 255, 255, 0.16);
            --accent-cyan: #00FFCC;
            --accent-blue: #3B82F6;
            --accent-violet: #8B5CF6;
            --accent-pink: #EC4899;
            --accent-green: #22C55E;
            --glow-cyan: rgba(0, 255, 204, 0.18);
            --glow-blue: rgba(59, 130, 246, 0.16);
            --shadow-glass: 0 18px 55px rgba(0, 0, 0, 0.34);
            --shadow-soft: 0 12px 34px rgba(0, 0, 0, 0.24);
            --radius-xl: 24px;
            --radius-lg: 18px;
            --radius-md: 14px;
        }

        .stApp {
            font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-primary);
            background-color: var(--bg-base);
            background-image:
                radial-gradient(circle at 16% 22%, rgba(0, 255, 204, 0.17), transparent 26%),
                radial-gradient(circle at 82% 12%, rgba(59, 130, 246, 0.18), transparent 28%),
                radial-gradient(circle at 50% 105%, rgba(139, 92, 246, 0.14), transparent 32%),
                linear-gradient(180deg, #0B0F19 0%, #0F172A 48%, #0B0F19 100%);
            background-attachment: fixed;
        }

        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            z-index: -2;
            pointer-events: none;
            background-image:
                linear-gradient(to right, rgba(148, 163, 184, 0.055) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
            background-size: 44px 44px;
            mask-image: radial-gradient(circle at center, black 36%, transparent 92%);
            -webkit-mask-image: radial-gradient(circle at center, black 36%, transparent 92%);
        }

        header[data-testid="stHeader"] {
            background: rgba(11, 15, 25, 0.70);
            backdrop-filter: blur(16px);
        }

        footer {
            visibility: hidden;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }

        h1, h2, h3, h4, h5, h6,
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            color: var(--text-primary);
            letter-spacing: -0.035em;
        }

        p, label, span {
            color: inherit;
        }

        /* --------------------------------------------------
           Sidebar
        -------------------------------------------------- */

        section[data-testid="stSidebar"] {
            background:
                radial-gradient(circle at 35% 0%, rgba(0, 255, 204, 0.14), transparent 28%),
                linear-gradient(180deg, rgba(11, 15, 25, 0.98) 0%, rgba(15, 23, 42, 0.98) 56%, rgba(17, 25, 40, 0.96) 100%) !important;
            border-right: 1px solid var(--border-subtle);
            box-shadow: 10px 0 32px rgba(0, 0, 0, 0.32);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
        }

        section[data-testid="stSidebar"] * {
            color: var(--text-primary) !important;
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            font-weight: 900;
            letter-spacing: -0.04rem;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label {
            padding: 0.35rem 0.35rem;
            border-radius: 14px;
            transition: background 0.18s ease, transform 0.18s ease;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background-color: rgba(255,255,255,0.08);
            transform: translateX(2px);
        }

        /* --------------------------------------------------
           Hero
        -------------------------------------------------- */

        .hero {
            position: relative;
            overflow: hidden;
            padding: 4rem 3rem;
            border-radius: 28px;
            background:
                linear-gradient(145deg, rgba(17, 25, 40, 0.86) 0%, rgba(11, 15, 25, 0.64) 100%);
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-glass);
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
            margin-bottom: 1.55rem;
        }

        .hero::before {
            content: "";
            position: absolute;
            width: 380px;
            height: 380px;
            border-radius: 999px;
            top: -140px;
            right: -130px;
            background: radial-gradient(circle, rgba(0, 255, 204, 0.24), transparent 62%);
            filter: blur(6px);
        }

        .hero::after {
            content: "";
            position: absolute;
            width: 280px;
            height: 280px;
            border-radius: 999px;
            bottom: -120px;
            left: 42%;
            background: radial-gradient(circle, rgba(59, 130, 246, 0.18), transparent 64%);
            filter: blur(8px);
        }

        .hero-content {
            position: relative;
            z-index: 2;
        }

        .brand-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 1rem;
            border-radius: 9999px;
            background: rgba(0, 255, 204, 0.10);
            border: 1px solid rgba(0, 255, 204, 0.24);
            color: var(--accent-cyan);
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.055em;
            text-transform: uppercase;
            margin-bottom: 1.45rem;
            box-shadow: 0 0 26px rgba(0, 255, 204, 0.08);
        }

        .hero h1 {
            font-size: clamp(2.5rem, 5.3vw, 4.2rem);
            font-weight: 900;
            line-height: 1.04;
            margin-bottom: 1.4rem;
            letter-spacing: -0.065em;
            color: var(--text-primary);
            max-width: 1020px;
        }

        .gradient-text {
            background: linear-gradient(135deg, var(--accent-cyan) 0%, var(--accent-blue) 48%, var(--accent-violet) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        .hero p {
            font-size: 1.07rem;
            color: var(--text-muted);
            line-height: 1.75;
            max-width: 880px;
            margin-bottom: 0.9rem;
        }

        .hero strong {
            color: var(--text-primary);
            font-weight: 800;
        }

        .address-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.42rem 0.9rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.055);
            border: 1px solid var(--border-subtle);
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin-top: 0.45rem;
        }

        .hero-stats {
            display: flex;
            flex-wrap: wrap;
            gap: 0.85rem;
            margin-top: 1.25rem;
        }

        .hero-stat {
            padding: 0.78rem 1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.055);
            border: 1px solid var(--border-subtle);
            min-width: 165px;
            transition: all 0.22s ease;
        }

        .hero-stat:hover {
            transform: translateY(-4px);
            border-color: rgba(0, 255, 204, 0.32);
            box-shadow: 0 14px 32px rgba(0, 255, 204, 0.08);
        }

        .hero-stat strong {
            display: block;
            font-size: 1.03rem;
            color: var(--text-primary);
        }

        .hero-stat span {
            display: block;
            font-size: 0.80rem;
            color: var(--text-muted);
            margin-top: 0.16rem;
        }

        /* --------------------------------------------------
           Cards
        -------------------------------------------------- */

        .info-card {
            position: relative;
            padding: 1.45rem 1.45rem;
            border-radius: 22px;
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-soft);
            min-height: 184px;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            transition: all 0.25s ease;
        }

        .info-card:hover {
            transform: translateY(-5px);
            border-color: rgba(0, 255, 204, 0.42);
            box-shadow: 0 16px 44px rgba(0, 255, 204, 0.10);
        }

        .info-card h3 {
            margin-top: 0;
            color: var(--accent-cyan);
            font-size: 1.14rem;
            margin-bottom: 0.75rem;
            font-weight: 800;
        }

        .info-card p {
            color: var(--text-muted);
            font-size: 0.95rem;
            line-height: 1.66;
            margin-bottom: 0;
        }

        .section-title {
            font-size: 1.65rem;
            font-weight: 900;
            color: var(--text-primary);
            margin-top: 1.55rem;
            margin-bottom: 0.75rem;
            letter-spacing: -0.045rem;
        }

        .small-note {
            font-size: 0.95rem;
            color: var(--text-muted);
            line-height: 1.60;
            margin-bottom: 0.85rem;
        }

        .map-intro-card {
            padding: 1.35rem 1.45rem;
            border-radius: 24px;
            background:
                linear-gradient(145deg, rgba(17, 25, 40, 0.86), rgba(15, 23, 42, 0.74));
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-soft);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            margin-top: 1.45rem;
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
        }

        .map-intro-card::after {
            content: "";
            position: absolute;
            width: 180px;
            height: 180px;
            border-radius: 999px;
            right: -70px;
            top: -70px;
            background: radial-gradient(circle, rgba(0,255,204,0.19), transparent 65%);
            filter: blur(7px);
        }

        .map-intro-kicker {
            position: relative;
            z-index: 2;
            display: inline-flex;
            align-items: center;
            padding: 0.32rem 0.76rem;
            border-radius: 999px;
            background: rgba(0, 255, 204, 0.10);
            border: 1px solid rgba(0, 255, 204, 0.22);
            color: var(--accent-cyan);
            font-size: 0.84rem;
            font-weight: 800;
            margin-bottom: 0.70rem;
        }

        .map-intro-card h2 {
            position: relative;
            z-index: 2;
            margin: 0;
            color: var(--text-primary);
            font-size: 1.52rem;
            font-weight: 900;
            letter-spacing: -0.045rem;
        }

        .map-intro-card p {
            position: relative;
            z-index: 2;
            margin-top: 0.62rem;
            margin-bottom: 0;
            color: var(--text-muted);
            font-size: 0.98rem;
            line-height: 1.68;
            max-width: 930px;
        }

        .cta-box {
            padding: 1.15rem 1.25rem;
            border-radius: 20px;
            background:
                linear-gradient(145deg, rgba(0,255,204,0.09), rgba(59,130,246,0.07));
            border: 1px solid rgba(0,255,204,0.18);
            border-left: 6px solid var(--accent-cyan);
            color: var(--text-secondary);
            margin-top: 1rem;
            box-shadow: var(--shadow-soft);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }

        .cta-box strong {
            color: var(--accent-cyan);
        }

        .open-house-card {
            display: grid;
            grid-template-columns: 120px 1fr;
            gap: 1.35rem;
            align-items: stretch;
            padding: 1.35rem;
            border-radius: 24px;
            background:
                linear-gradient(145deg, rgba(30, 41, 59, 0.84), rgba(15, 23, 42, 0.92));
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-soft);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            margin-top: 1.35rem;
            margin-bottom: 1.35rem;
            overflow: hidden;
            position: relative;
        }

        .open-house-card::after {
            content: "";
            position: absolute;
            width: 210px;
            height: 210px;
            border-radius: 999px;
            right: -80px;
            top: -90px;
            background: radial-gradient(circle, rgba(59,130,246,0.22), transparent 65%);
            filter: blur(7px);
        }

        .calendar-tile {
            position: relative;
            z-index: 2;
            border-radius: 18px;
            overflow: hidden;
            background: rgba(0,0,0,0.24);
            border: 1px solid var(--border-strong);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.08), 0 14px 26px rgba(0,0,0,0.22);
            text-align: center;
            min-height: 132px;
        }

        .calendar-month {
            background: linear-gradient(135deg, rgba(0,255,204,0.20), rgba(59,130,246,0.24));
            color: var(--accent-cyan);
            padding: 0.62rem 0.4rem;
            font-weight: 800;
            letter-spacing: 0.11rem;
            font-size: 0.82rem;
        }

        .calendar-day {
            font-size: 3.05rem;
            line-height: 1;
            font-weight: 900;
            color: var(--text-primary);
            padding-top: 0.58rem;
        }

        .calendar-caption {
            color: var(--text-muted);
            font-size: 0.78rem;
            padding-bottom: 0.70rem;
        }

        .open-house-content {
            position: relative;
            z-index: 2;
        }

        .open-house-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-weight: 800;
            color: var(--accent-cyan);
            font-size: 0.86rem;
            padding: 0.32rem 0.76rem;
            border-radius: 999px;
            background: rgba(0, 255, 204, 0.09);
            border: 1px solid rgba(0, 255, 204, 0.20);
            margin-bottom: 0.70rem;
        }

        .open-house-content h3 {
            margin: 0;
            color: var(--text-primary);
            font-size: 1.42rem;
            font-weight: 900;
            letter-spacing: -0.04rem;
        }

        .open-house-content p {
            color: var(--text-muted);
            line-height: 1.68;
            margin-top: 0.55rem;
            margin-bottom: 0.85rem;
        }

        .event-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.58rem;
            margin-top: 0.85rem;
        }

        .event-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.40rem 0.76rem;
            border-radius: 999px;
            color: var(--text-secondary);
            background: rgba(255,255,255,0.055);
            border: 1px solid var(--border-subtle);
            font-size: 0.86rem;
            font-weight: 650;
        }

        /* --------------------------------------------------
           Plotly, forms and Streamlit elements
        -------------------------------------------------- */

        div[data-testid="stForm"] {
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            border-radius: 24px;
            padding: 1.55rem;
            box-shadow: var(--shadow-soft);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
        }

        .stButton > button {
            border-radius: 14px;
            border: 0;
            padding: 0.70rem 1.55rem;
            font-weight: 800;
            background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
            color: #020617 !important;
            box-shadow: 0 14px 28px rgba(0,255,204,0.14);
            transition: transform 0.18s ease, box-shadow 0.18s ease, opacity 0.18s ease;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 36px rgba(0,255,204,0.20);
            opacity: 0.94;
        }

        div[data-testid="stMetric"] {
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 1rem;
            box-shadow: var(--shadow-soft);
        }

        div[data-testid="stMetric"] * {
            color: var(--text-primary) !important;
        }

        div[data-testid="stExpander"] {
            border-radius: 18px;
            border: 1px solid var(--border-subtle);
            background: rgba(17,25,40,0.62);
            box-shadow: var(--shadow-soft);
        }

        [data-testid="stDataFrame"] {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-soft);
        }

        .stAlert {
            border-radius: 16px;
        }

        @media (max-width: 768px) {
            .hero {
                padding: 2.2rem 1.45rem;
                border-radius: 22px;
            }

            .hero h1 {
                font-size: 2.25rem;
            }

            .hero-stats {
                flex-direction: column;
            }

            .open-house-card {
                grid-template-columns: 1fr;
            }

            .calendar-tile {
                max-width: 145px;
            }
        }
        </style>
        """
    )

aplicar_estilos()


# ==============================================================================
# 2. DEFINICIÓN DE RUTAS
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_REGRESSION_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_regresion.csv"

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_REGRESSION_PATH = MODELS_DIR / "model_regression.joblib"
FEATURES_REGRESSION_PATH = MODELS_DIR / "features_regression.joblib"

MODEL_CLASSIFICATION_PATH = MODELS_DIR / "model_classification.joblib"
FEATURES_CLASSIFICATION_PATH = MODELS_DIR / "features_classification.joblib"


# ==============================================================================
# 3. FUNCIONES AUXILIARES
# ==============================================================================

MESES_ES = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]

MESES_CORTOS_ES = [
    "ENE", "FEB", "MAR", "ABR", "MAY", "JUN",
    "JUL", "AGO", "SEP", "OCT", "NOV", "DIC"
]

DIAS_ES = [
    "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"
]


def obtener_proximo_open_house():
    hoy = date.today()

    dias_hasta_sabado = (5 - hoy.weekday()) % 7
    if dias_hasta_sabado == 0:
        dias_hasta_sabado = 7

    fecha_evento = hoy + timedelta(days=dias_hasta_sabado)

    return {
        "dia": f"{fecha_evento.day:02d}",
        "mes_corto": MESES_CORTOS_ES[fecha_evento.month - 1],
        "fecha_larga": (
            f"{DIAS_ES[fecha_evento.weekday()].capitalize()} "
            f"{fecha_evento.day} de {MESES_ES[fecha_evento.month - 1]} de {fecha_evento.year}"
        ),
        "horario": "10:00 a.m. – 2:00 p.m."
    }


# ==============================================================================
# 4. CARGA DE MODELOS, CARACTERÍSTICAS Y DATOS
# ==============================================================================

@st.cache_resource
def cargar_modelos():
    modelo_regresion = joblib.load(MODEL_REGRESSION_PATH)
    modelo_clasificacion = joblib.load(MODEL_CLASSIFICATION_PATH)
    return modelo_regresion, modelo_clasificacion


@st.cache_data
def cargar_features():
    features_regression = joblib.load(FEATURES_REGRESSION_PATH)
    features_classification = joblib.load(FEATURES_CLASSIFICATION_PATH)
    return features_regression, features_classification


@st.cache_data
def cargar_datos_regresion_intro():
    df = pd.read_csv(DATA_REGRESSION_PATH)

    columnas = [
        "date",
        "price",
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "view",
        "condition",
        "grade",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "zipcode",
        "lat",
        "long"
    ]

    df = df[columnas].dropna(subset=["price", "lat", "long"]).copy()

    df["property_id"] = df.index

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["Fecha de venta"] = df["date"].dt.strftime("%d/%m/%Y").fillna("No disponible")

    df["Precio"] = df["price"].map(lambda x: f"${x:,.0f}")
    df["Habitaciones"] = df["bedrooms"]
    df["Baños"] = df["bathrooms"]
    df["Área habitable"] = df["sqft_living"]
    df["Área lote"] = df["sqft_lot"]
    df["Pisos"] = df["floors"]
    df["Frente al agua"] = df["waterfront"].map(lambda x: "Sí" if x == 1 else "No")
    df["Vista"] = df["view"]
    df["Condición"] = df["condition"]
    df["Calidad"] = df["grade"]
    df["Área sobre suelo"] = df["sqft_above"]
    df["Área sótano"] = df["sqft_basement"]
    df["Año construcción"] = df["yr_built"]
    df["Código postal"] = df["zipcode"]

    df_ordenado = df.sort_values("date", ascending=False, na_position="last").copy()
    df_ultimas = df_ordenado.head(20).copy()

    if df.shape[0] > 1400:
        df_mapa = df.sample(1400, random_state=42).copy()
    else:
        df_mapa = df.copy()

    return df_mapa, df_ultimas


try:
    modelo_regresion, modelo_clasificacion = cargar_modelos()
    features_regression, features_classification = cargar_features()
except FileNotFoundError as e:
    st.error("No se encontraron los archivos de modelos o características.")
    st.code(str(e))
    st.stop()


# ==============================================================================
# 5. LISTAS DE VARIABLES ESPERADAS
# ==============================================================================

FEATURES_REGRESSION_ORIG = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "zipcode",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "sale_year",
    "sale_month",
    "is_renovated",
    "years_since_renovation"
]

FEATURES_CLASSIFICATION_ORIG = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6"
]

if any("__" in str(col) for col in features_regression):
    features_regression = FEATURES_REGRESSION_ORIG

if any("__" in str(col) for col in features_classification):
    features_classification = FEATURES_CLASSIFICATION_ORIG

features_regression = list(features_regression)
features_classification = list(features_classification)


# ==============================================================================
# 5.1 ESTADO VISUAL DEL UNIVERSO ACTIVO
# ==============================================================================

if "universo_inicio" not in st.session_state:
    st.session_state["universo_inicio"] = "Dunphy Real Estate"


# ==============================================================================
# 6. BARRA LATERAL DE NAVEGACIÓN (SAAS MODERN UI)
# ==============================================================================

with st.sidebar:
    # Logo o branding superior personalizado
    render_html(
        """
        <h2 style="margin-bottom: 0; font-weight: 900; letter-spacing: -1px; font-size: 1.8rem;">
            <span style="background: linear-gradient(135deg, #F8FAFC 0%, #94A3B8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">Dunphy</span>
            <span style="background: linear-gradient(135deg, #00FFCC 0%, #3B82F6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">Analytics</span>
        </h2>
        <p style="color: #94A3B8; font-size: 0.85rem; margin-top: 2px; margin-bottom: 25px; font-weight: 500;">
            Real Estate · Credit Risk · Machine Learning
        </p>
        """
    )

    # Menú de opciones estilizado
    pagina = option_menu(
        menu_title=None,
        options=["Inicio", "Predicción de viviendas", "Predicción de default"],
        icons=["house-door", "building", "credit-card"],
        default_index=0,
        styles={
            "container": {
                "padding": "0!important",
                "background-color": "transparent"
            },
            "icon": {
                "color": "#94A3B8",
                "font-size": "1.1rem"
            },
            "nav-link": {
                "font-size": "0.95rem",
                "text-align": "left",
                "margin": "8px 0px",
                "padding": "10px 15px",
                "border-radius": "12px",
                "color": "#F8FAFC",
                "font-weight": "400",
                "transition": "all 0.2s ease",
                "--hover-color": "rgba(0, 255, 204, 0.05)"
            },
            "nav-link-selected": {
                "background-color": "rgba(59, 130, 246, 0.15)",
                "border-left": "4px solid #00FFCC",
                "font-weight": "600",
                "color": "#00FFCC"
            },
        }
    )

    # El perfil del panel lateral depende del universo activo.
    # En el inicio lo determina el selector horizontal; en los módulos predictivos
    # lo fijamos de acuerdo con el modelo correspondiente.
    contexto_sidebar = st.session_state.get(
        "universo_inicio",
        "Dunphy Real Estate"
    )

    if pagina == "Predicción de viviendas":
        contexto_sidebar = "Dunphy Real Estate"
        st.session_state["universo_inicio"] = "Dunphy Real Estate"

    elif pagina == "Predicción de default":
        contexto_sidebar = "Saul Goodman & Associates"
        st.session_state["universo_inicio"] = "Saul Goodman & Associates"

    if contexto_sidebar == "Dunphy Real Estate":
        iniciales_perfil = "PD"
        nombre_perfil = "Phil Dunphy"
        cargo_perfil = "Senior Realtor"
        color_principal = "#00FFCC"
        color_secundario = "#3B82F6"
        modulo_1 = "🏡 Price Engine"
        estado_1 = "🟢 Online"
        modulo_2 = "⚡ XGBoost Regressor"
        estado_2 = "Active"

    else:
        iniciales_perfil = "SG"
        nombre_perfil = "Saul Goodman"
        cargo_perfil = "Credit Risk Counsel"
        color_principal = "#F7D774"
        color_secundario = "#D97706"
        modulo_1 = "⚖️ Credit Desk"
        estado_1 = "🟢 Online"
        modulo_2 = "⚡ XGBoost Classifier"
        estado_2 = "Active"

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    # Tarjeta de perfil dinámica
    st.markdown(
        f"""
        <div style="
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 15px;
            display: flex;
            align-items: center;
            gap: 15px;
            backdrop-filter: blur(10px);
        ">
            <div style="
                width: 42px;
                height: 42px;
                border-radius: 50%;
                background: linear-gradient(135deg, {color_principal}, {color_secundario});
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 900;
                color: #0B0F19;
                font-size: 1.1rem;
            ">
                {iniciales_perfil}
            </div>
            <div>
                <div style="font-size: 0.95rem; font-weight: 800; color: #F8FAFC; line-height: 1.2;">
                    {nombre_perfil}
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8;">
                    {cargo_perfil}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Estado del sistema dinámico
    st.markdown(
        "<hr style='border-color: rgba(255,255,255,0.08); margin: 20px 0;'>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="font-size: 0.8rem; color: #94A3B8;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                <span>{modulo_1}</span>
                <span style="color: {color_principal};">{estado_1}</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span>{modulo_2}</span>
                <span style="color: {color_principal};">{estado_2}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================================================================
# 7. PÁGINA DE INICIO (DUAL: REAL ESTATE & CREDIT RISK)
# ==============================================================================

def pagina_inicio():
    indice_universo = 0

    if st.session_state.get("universo_inicio") == "Saul Goodman & Associates":
        indice_universo = 1

    universo_inicio = option_menu(
        menu_title=None,
        options=[
            "Dunphy Real Estate",
            "Saul Goodman & Associates"
        ],
        icons=[
            "house-door-fill",
            "briefcase-fill"
        ],
        orientation="horizontal",
        default_index=indice_universo,
        styles={
            "container": {
                "padding": "0.35rem",
                "background": "rgba(17, 25, 40, 0.78)",
                "border": "1px solid rgba(255, 255, 255, 0.09)",
                "border-radius": "22px",
                "box-shadow": "0 12px 34px rgba(0,0,0,0.24)",
                "margin-bottom": "1.35rem"
            },
            "icon": {
                "color": "#94A3B8",
                "font-size": "1.25rem"
            },
            "nav-link": {
                "font-size": "1rem",
                "text-align": "center",
                "margin": "0.15rem",
                "padding": "0.95rem 1.15rem",
                "border-radius": "18px",
                "color": "#CBD5E1",
                "font-weight": "700",
                "letter-spacing": "-0.02rem",
                "background-color": "transparent",
                "border": "1px solid transparent",
                "transition": "all 0.22s ease",
                "--hover-color": "rgba(255, 255, 255, 0.045)"
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, rgba(0,255,204,0.16), rgba(59,130,246,0.18))",
                "border": "1px solid rgba(0,255,204,0.32)",
                "box-shadow": "0 12px 28px rgba(0,255,204,0.10)",
                "color": "#00FFCC",
                "font-weight": "900"
            },
        }
    )

    if universo_inicio != st.session_state.get("universo_inicio"):
        st.session_state["universo_inicio"] = universo_inicio
        st.rerun()

    # --------------------------------------------------------------------------
    # PESTAÑA 1: DUNPHY REAL ESTATE / MODELO DE REGRESIÓN
    # --------------------------------------------------------------------------

    if universo_inicio == "Dunphy Real Estate":
        df_mapa, df_ultimas = cargar_datos_regresion_intro()
        open_house = obtener_proximo_open_house()

        render_html(
            """
            <div class="hero">
                <div class="hero-content">
                    <div class="brand-pill">Dunphy Real Estate · Seattle & King County</div>
                    <h1>Bienvenido a la inmobiliaria donde los <span class="gradient-text">datos también opinan</span></h1>
                    <p>Desde nuestra oficina en <strong>1127 Lake Union Ave N, Seattle, WA 98109</strong>, ayudamos a compradores curiosos, vendedores indecisos y agentes con exceso de café a estimar precios de vivienda usando Machine Learning.</p>
                    <p>Nuestro modelo fue entrenado con propiedades vendidas recientemente en King County. Analiza ubicación, área habitable, calidad de construcción, vista, condición general, vecindario y otros atributos para entregar una estimación clara del precio.</p>
                    <p>En Dunphy Real Estate creemos que una buena casa necesita luz natural, buena ubicación y, si es posible, un modelo predictivo que no entre en pánico durante el open house.</p>
                    <div class="address-pill">Oficina principal · 1127 Lake Union Ave N · Seattle, WA 98109</div>
                    <div class="hero-stats">
                        <div class="hero-stat"><strong>King County</strong><span>Mercado inmobiliario analizado</span></div>
                        <div class="hero-stat"><strong>ML + datos reales</strong><span>Predicción con modelo entrenado</span></div>
                        <div class="hero-stat"><strong>Precio estimado</strong><span>Salida del modelo de regresión</span></div>
                    </div>
                </div>
            </div>
            """
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            render_html(
                """
                <div class="info-card">
                    <h3>¿Qué hace el modelo?</h3>
                    <p>Estima el precio de venta de una vivienda a partir de sus características físicas, geográficas y de calidad. No reemplaza al agente inmobiliario, pero sí le da una segunda opinión con menos corbata y más datos.</p>
                </div>
                """
            )

        with col2:
            render_html(
                """
                <div class="info-card">
                    <h3>¿Dónde ocurre?</h3>
                    <p>El escenario corresponde a viviendas vendidas en King County, Washington, una zona donde la ubicación puede cambiar bastante el valor de una propiedad. Seattle no perdona una mala latitud.</p>
                </div>
                """
            )

        with col3:
            render_html(
                """
                <div class="info-card">
                    <h3>¿Cómo se usa?</h3>
                    <p>Explora el mapa, revisa las últimas propiedades vendidas y luego entra al módulo de predicción para simular una vivienda nueva. La app estimará su precio con el modelo entrenado.</p>
                </div>
                """
            )

        render_html(
            f"""
            <div class="open-house-card">
                <div class="calendar-tile">
                    <div class="calendar-month">{open_house["mes_corto"]}</div>
                    <div class="calendar-day">{open_house["dia"]}</div>
                    <div class="calendar-caption">Open House</div>
                </div>
                <div class="open-house-content">
                    <div class="open-house-kicker">Next Open House · Save the date</div>
                    <h3>Ven a conocer nuestras propiedades disponibles</h3>
                    <p>Agenda una visita con Dunphy Real Estate y revisa opciones seleccionadas en Seattle, Queen Anne, Ballard y alrededores. Trae tus preguntas, tu lista de deseos y, si vienes con Phil, por favor no le menciones a Gil Thorpe.</p>
                    <div class="event-meta">
                        <span class="event-pill">📅 {open_house["fecha_larga"]}</span>
                        <span class="event-pill">🕒 {open_house["horario"]}</span>
                        <span class="event-pill">📍 1127 Lake Union Ave N</span>
                        <span class="event-pill">🏡 Tour guiado</span>
                    </div>
                </div>
            </div>
            """
        )

        render_html(
            """
            <div class="map-intro-card">
                <div class="map-intro-kicker">Explora el mercado reciente</div>
                <h2>Propiedades vendidas recientemente</h2>
                <p>Cada punto representa una propiedad vendida en King County. Al pasar el mouse sobre el mapa, podrás ver el precio de venta, la fecha, el área habitable, el número de habitaciones, la calidad de construcción y el código postal. Aquí el barrio también opina.</p>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Mapa interactivo de propiedades
        # ----------------------------------------------------------------------

        fig = px.scatter_mapbox(
            df_mapa,
            lat="lat",
            lon="long",
            color="price",
            size="sqft_living",
            size_max=12,
            zoom=8.8,
            height=580,
            custom_data=[
                "property_id",
                "Precio",
                "Fecha de venta",
                "Habitaciones",
                "Baños",
                "Área habitable",
                "Calidad",
                "Código postal"
            ],
            color_continuous_scale="Tealgrn"
        )

        fig.update_traces(
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "<br>"
                "Fecha de venta: %{customdata[2]}<br>"
                "Habitaciones: %{customdata[3]}<br>"
                "Baños: %{customdata[4]}<br>"
                "Área habitable: %{customdata[5]:,.0f} sqft<br>"
                "Calidad: %{customdata[6]}<br>"
                "Código postal: %{customdata[7]}<br>"
                "<extra></extra>"
            )
        )

        # CARTO Basemaps authentication
        try:
            carto_key = str(st.secrets.get("CARTO_API_KEY", "")).strip()
        except FileNotFoundError:
            carto_key = ""

        if carto_key:
            base_tiles = (
                "https://basemaps.cartocdn.com/rastertiles/"
                "dark_nolabels/{z}/{x}/{y}.png?key=" + carto_key
            )

            label_tiles = (
                "https://basemaps.cartocdn.com/rastertiles/"
                "dark_only_labels/{z}/{x}/{y}.png?key=" + carto_key
            )

            carto_layers = [
                {
                    "below": "traces",
                    "sourcetype": "raster",
                    "source": [base_tiles],
                    "sourceattribution": "OpenStreetMap contributors | CARTO",
                    "opacity": 1.0
                },
                {
                    "sourcetype": "raster",
                    "source": [label_tiles],
                    "sourceattribution": "OpenStreetMap contributors | CARTO",
                    "opacity": 1.0
                }
            ]

            basemap_style = "white-bg"

            st.caption(
                "Map data: ? OpenStreetMap contributors ? ? CARTO"
            )
        else:
            carto_layers = []
            basemap_style = "open-street-map"

            st.info(
                "CARTO API Key not configured. "
                "Using OpenStreetMap as fallback."
            )

        fig.update_layout(
            mapbox_style=basemap_style,
            mapbox_layers=carto_layers,
            dragmode="zoom",
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            coloraxis_colorbar=dict(
                title="Precio",
                tickprefix="$",
                tickformat=",.0f"
            ),
            hoverlabel=dict(
                bgcolor="rgba(15,23,42,0.96)",
                bordercolor="rgba(0,255,204,0.35)",
                font_size=15,
                font_color="#F8FAFC",
                font_family="Inter, Arial"
            )
        )

        try:
            map_event = st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "scrollZoom": True,
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"]
                },
                key="mapa_propiedades",
                on_select="rerun",
                selection_mode="points"
            )
        except TypeError:
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "scrollZoom": True,
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"]
                }
            )
            map_event = None
            st.caption(
                "El zoom con la rueda del mouse está activo. Para activar selección por clic, "
                "actualiza Streamlit con: pip install --upgrade streamlit"
            )

        # ----------------------------------------------------------------------
        # Ficha de propiedad seleccionada
        # ----------------------------------------------------------------------

        puntos_seleccionados = []

        if map_event is not None:
            try:
                puntos_seleccionados = map_event.selection.points
            except Exception:
                try:
                    puntos_seleccionados = map_event["selection"]["points"]
                except Exception:
                    puntos_seleccionados = []

        if puntos_seleccionados:
            punto = puntos_seleccionados[0]
            property_id = int(punto["customdata"][0])

            propiedad = df_mapa.loc[df_mapa["property_id"] == property_id].iloc[0]

            render_html(
                f"""
                <div class="cta-box">
                    <strong>Propiedad seleccionada:</strong> {propiedad["Precio"]}<br>
                    Fecha de venta: {propiedad["Fecha de venta"]}<br>
                    Habitaciones: {propiedad["Habitaciones"]} ·
                    Baños: {propiedad["Baños"]} ·
                    Área habitable: {propiedad["Área habitable"]:,.0f} sqft ·
                    Código postal: {propiedad["Código postal"]}
                </div>
                """
            )

            col_a, col_b, col_c, col_d = st.columns(4)

            with col_a:
                st.metric("Precio de venta", propiedad["Precio"])
                st.metric("Habitaciones", int(propiedad["Habitaciones"]))

            with col_b:
                st.metric("Baños", propiedad["Baños"])
                st.metric("Pisos", propiedad["Pisos"])

            with col_c:
                st.metric("Área habitable", f'{propiedad["Área habitable"]:,.0f} sqft')
                st.metric("Área lote", f'{propiedad["Área lote"]:,.0f} sqft')

            with col_d:
                st.metric("Calidad", int(propiedad["Calidad"]))
                st.metric("Condición", int(propiedad["Condición"]))

            with st.expander("Ver información completa de la propiedad"):
                detalle_propiedad = pd.DataFrame(
                    {
                        "Característica": [
                            "Fecha de venta",
                            "Precio",
                            "Habitaciones",
                            "Baños",
                            "Área habitable",
                            "Área del lote",
                            "Pisos",
                            "Frente al agua",
                            "Vista",
                            "Condición",
                            "Calidad",
                            "Área sobre nivel del suelo",
                            "Área de sótano",
                            "Año de construcción",
                            "Código postal",
                            "Latitud",
                            "Longitud"
                        ],
                        "Valor": [
                            propiedad["Fecha de venta"],
                            propiedad["Precio"],
                            propiedad["Habitaciones"],
                            propiedad["Baños"],
                            f'{propiedad["Área habitable"]:,.0f} sqft',
                            f'{propiedad["Área lote"]:,.0f} sqft',
                            propiedad["Pisos"],
                            propiedad["Frente al agua"],
                            propiedad["Vista"],
                            propiedad["Condición"],
                            propiedad["Calidad"],
                            f'{propiedad["Área sobre suelo"]:,.0f} sqft',
                            f'{propiedad["Área sótano"]:,.0f} sqft',
                            propiedad["Año construcción"],
                            propiedad["Código postal"],
                            round(propiedad["lat"], 5),
                            round(propiedad["long"], 5)
                        ]
                    }
                )

                st.dataframe(
                    detalle_propiedad,
                    use_container_width=True,
                    hide_index=True
                )
        else:
            st.caption("Haz clic sobre una propiedad del mapa para ver su ficha completa.")

        # ----------------------------------------------------------------------
        # Últimas propiedades vendidas en formato visual
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(17, 25, 40, 0.86), rgba(15, 23, 42, 0.74)); border: 1px solid rgba(255,255,255,0.09); box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.4rem; margin-bottom: 0.9rem;">
                <div style="display: inline-flex; padding: 0.32rem 0.76rem; border-radius: 999px; background: rgba(0,255,204,0.10); border: 1px solid rgba(0,255,204,0.22); color: #00FFCC; font-size: 0.84rem; font-weight: 800; margin-bottom: 0.70rem;">
                    Registro reciente de ventas
                </div>
                <h2 style="margin: 0; color: #F8FAFC; font-size: 1.52rem; font-weight: 900; letter-spacing: -0.045rem;">
                    Últimas 20 propiedades vendidas
                </h2>
                <p style="margin-top: 0.62rem; margin-bottom: 0; color: #94A3B8; font-size: 0.98rem; line-height: 1.68; max-width: 930px;">
                    Una vista compacta de las ventas más recientes del conjunto de datos. Ideal para comparar rápidamente precio, tamaño, calidad y ubicación antes de usar el modelo predictivo.
                </p>
            </div>
            """
        )

        df_tabla = df_ultimas[
            [
                "Fecha de venta",
                "Precio",
                "Habitaciones",
                "Baños",
                "Área habitable",
                "Calidad",
                "Código postal",
                "lat",
                "long"
            ]
        ].copy()

        df_tabla = df_tabla.rename(
            columns={
                "lat": "Latitud",
                "long": "Longitud"
            }
        )

        filas_tabla = ""

        for _, row in df_tabla.iterrows():
            habitaciones = int(row["Habitaciones"]) if pd.notna(row["Habitaciones"]) else "N/D"
            banos = f'{float(row["Baños"]):.1f}' if pd.notna(row["Baños"]) else "N/D"
            area = f'{float(row["Área habitable"]):,.0f} sqft' if pd.notna(row["Área habitable"]) else "N/D"
            calidad = int(row["Calidad"]) if pd.notna(row["Calidad"]) else "N/D"
            codigo_postal = int(row["Código postal"]) if pd.notna(row["Código postal"]) else "N/D"
            latitud = round(float(row["Latitud"]), 4) if pd.notna(row["Latitud"]) else "N/D"
            longitud = round(float(row["Longitud"]), 4) if pd.notna(row["Longitud"]) else "N/D"

            filas_tabla += f"""
            <tr style="border-bottom: 1px solid rgba(255,255,255,0.07);">
                <td style="padding: 0.90rem 0.95rem; color: #CBD5E1; font-size: 0.88rem;">{row["Fecha de venta"]}</td>
                <td style="padding: 0.90rem 0.95rem; color: #00FFCC; font-size: 0.92rem; font-weight: 800;">{row["Precio"]}</td>
                <td style="padding: 0.90rem 0.95rem; color: #F8FAFC; font-size: 0.88rem;">{habitaciones}</td>
                <td style="padding: 0.90rem 0.95rem; color: #F8FAFC; font-size: 0.88rem;">{banos}</td>
                <td style="padding: 0.90rem 0.95rem; color: #CBD5E1; font-size: 0.88rem;">{area}</td>
                <td style="padding: 0.90rem 0.95rem; color: #F7D774; font-size: 0.88rem; font-weight: 700;">{calidad}</td>
                <td style="padding: 0.90rem 0.95rem; color: #CBD5E1; font-size: 0.88rem;">{codigo_postal}</td>
                <td style="padding: 0.90rem 0.95rem; color: #94A3B8; font-size: 0.84rem;">{latitud}, {longitud}</td>
            </tr>
            """

        render_html(
            f"""
            <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(255,255,255,0.09); border-radius: 22px; overflow: hidden; box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-bottom: 1rem;">
                <div style="max-height: 560px; overflow-y: auto;">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead style="position: sticky; top: 0; background: rgba(15,23,42,0.98); z-index: 3;">
                            <tr>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Fecha</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Precio</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Hab.</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Baños</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Área</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Calidad</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">ZIP</th>
                                <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08rem;">Coordenadas</th>
                            </tr>
                        </thead>
                        <tbody>
                            {filas_tabla}
                        </tbody>
                    </table>
                </div>
            </div>
            """
        )

        # with st.expander("Ver tabla técnica en formato interactivo"):
        #     st.dataframe(
        #         df_tabla,
        #         use_container_width=True,
        #         hide_index=True
        #     )

        render_html(
            """
            <div class="cta-box">
                <strong>Próximo paso:</strong> entra a <em>Predicción de viviendas</em>, ajusta las características de una propiedad y deja que Dunphy Real Estate estime el precio. El modelo no abre la puerta durante la visita, pero por ahora hace bastante.
            </div>
            """
        )

        # --------------------------------------------------------------------------
    # PESTAÑA 2: SAUL GOODMAN & ASSOCIATES / MODELO DE CLASIFICACIÓN
    # --------------------------------------------------------------------------

    elif universo_inicio == "Saul Goodman & Associates":
        # ----------------------------------------------------------------------
        # Carga resumida de la base de clasificación para contextualizar el riesgo
        # ----------------------------------------------------------------------

        DATA_CLASSIFICATION_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_clasificacion.csv"

        try:
            df_credit = pd.read_csv(DATA_CLASSIFICATION_PATH)

            posibles_targets = [
                "default payment next month",
                "default_payment_next_month",
                "default",
                "DEFAULT",
                "Default",
                "target",
                "TARGET",
                "Y"
            ]

            target_col = None

            for col in posibles_targets:
                if col in df_credit.columns:
                    target_col = col
                    break

            if target_col is None:
                for col in df_credit.columns:
                    if "default" in col.lower():
                        target_col = col
                        break

            if target_col is not None:
                serie_default = pd.to_numeric(df_credit[target_col], errors="coerce").dropna()

                if serie_default.empty:
                    total_clientes = 30000
                    clientes_default = 6636
                    clientes_no_default = 23364
                else:
                    total_clientes = int(serie_default.shape[0])
                    clientes_default = int((serie_default == 1).sum())
                    clientes_no_default = int((serie_default == 0).sum())
            else:
                total_clientes = 30000
                clientes_default = 6636
                clientes_no_default = 23364

        except Exception:
            total_clientes = 30000
            clientes_default = 6636
            clientes_no_default = 23364

        pct_default = 100 * clientes_default / total_clientes
        pct_no_default = 100 * clientes_no_default / total_clientes

        # ----------------------------------------------------------------------
        # Hero narrativo
        # ----------------------------------------------------------------------

        render_html(
            f"""
            <div class="hero" style="background: linear-gradient(145deg, rgba(32, 25, 10, 0.88) 0%, rgba(11, 15, 25, 0.96) 100%); border-color: rgba(247, 215, 116, 0.24); box-shadow: 0 18px 55px rgba(247, 215, 116, 0.08);">
                <div class="hero-content">
                    <div class="brand-pill" style="color: #F7D774; border-color: rgba(247, 215, 116, 0.42); background: rgba(247, 215, 116, 0.10); box-shadow: 0 0 26px rgba(247, 215, 116, 0.10);">
                        Saul Goodman & Associates · Risk Management
                    </div>
                    <h1>Antes de vender una casa, conviene saber si el comprador <span style="background: linear-gradient(135deg, #F7D774, #D9ED92); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">pagará la próxima cuota.</span></h1>
                    <p>Dunphy Real Estate recibe cada vez más compradores internacionales interesados en propiedades de Seattle y King County. Una parte importante de esos prospectos llega desde Taiwán, con historiales financieros asociados a tarjetas de crédito, límites aprobados, saldos mensuales y pagos recientes.</p>
                    <p>Para organizar ese flujo de solicitudes, Dunphy trabaja con Saul Goodman & Associates como primera revisión interna. El modelo de clasificación estima si un cliente podría incumplir el pago de la próxima cuota de su tarjeta. Esa señal ayuda a decidir si el caso puede avanzar hacia una evaluación de crédito de vivienda o si antes necesita una revisión financiera más cuidadosa.</p>
                    <div class="hero-stats">
                        <div class="hero-stat" style="border-color: rgba(247, 215, 116, 0.30);"><strong>{total_clientes:,}</strong><span>Clientes estudiados</span></div>
                        <div class="hero-stat" style="border-color: rgba(247, 215, 116, 0.30);"><strong>Taiwán</strong><span>Historial crediticio</span></div>
                        <div class="hero-stat" style="border-color: rgba(247, 215, 116, 0.30);"><strong>XGBoost</strong><span>Modelo de clasificación</span></div>
                    </div>
                </div>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Tarjetas de explicación del problema
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; margin-bottom: 1.25rem;">
                <div class="info-card" style="border-top: 3px solid #F7D774;">
                    <h3 style="color: #F7D774;">¿Qué función cumple?</h3>
                    <p>Este módulo no aprueba créditos de vivienda de forma automática. Funciona como un primer filtro: identifica prospectos cuyo comportamiento reciente de tarjeta sugiere riesgo antes de iniciar una operación inmobiliaria en Estados Unidos.</p>
                </div>
                <div class="info-card" style="border-top: 3px solid #F7D774;">
                    <h3 style="color: #F7D774;">¿Qué observa el modelo?</h3>
                    <p>El expediente combina límite de crédito, historial de pagos, saldos facturados, pagos realizados y variables demográficas. En términos simples: revisa si el cliente viene cumpliendo o si sus últimos meses muestran señales financieras de alerta.</p>
                </div>
                <div class="info-card" style="border-top: 3px solid #F7D774;">
                    <h3 style="color: #F7D774;">¿Qué predice?</h3>
                    <p>Predice si el cliente pagará o no pagará la próxima cuota de su tarjeta de crédito. Esa predicción permite decidir si el prospecto puede avanzar hacia un crédito de vivienda o si necesita una evaluación adicional antes de continuar.</p>
                </div>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Bloque de alianza y contexto operativo
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(247, 215, 116, 0.08), rgba(15, 23, 42, 0.84)); border: 1px solid rgba(247, 215, 116, 0.22); box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1rem; margin-bottom: 1rem;">
                <div style="display: inline-flex; padding: 0.32rem 0.76rem; border-radius: 999px; background: rgba(247, 215, 116, 0.10); border: 1px solid rgba(247, 215, 116, 0.26); color: #F7D774; font-size: 0.84rem; font-weight: 800; margin-bottom: 0.70rem;">
                    Programa de compradores internacionales
                </div>
                <h2 style="margin: 0; color: #F8FAFC; font-size: 1.52rem; font-weight: 900; letter-spacing: -0.045rem;">
                    Dunphy Real Estate × Saul Goodman & Associates
                </h2>
                <p style="margin-top: 0.62rem; margin-bottom: 0; color: #94A3B8; font-size: 0.98rem; line-height: 1.68; max-width: 980px;">
                    Dunphy identifica propiedades, estima precios y acompaña a compradores extranjeros interesados en invertir o establecerse en King County. Saul Goodman & Associates revisa los perfiles financieros de prospectos vinculados al mercado taiwanés y entrega una señal temprana de riesgo antes de avanzar hacia una oferta, una carta de intención o una solicitud formal de crédito de vivienda.
                </p>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Indicadores compactos sin desbordamiento de texto
        # ----------------------------------------------------------------------

        render_html(
            f"""
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.9rem; margin-top: 1rem; margin-bottom: 1.1rem;">
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18); min-height: 112px;">
                    <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Clientes</div>
                    <div style="color: #F8FAFC; font-size: 1.65rem; font-weight: 900; line-height: 1.1;">{total_clientes:,}</div>
                    <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">perfiles revisados</div>
                </div>
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18); min-height: 112px;">
                    <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Modelo</div>
                    <div style="color: #F7D774; font-size: 1.35rem; font-weight: 900; line-height: 1.1;">XGBoost</div>
                    <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">clasificador final</div>
                </div>
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18); min-height: 112px;">
                    <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Default</div>
                    <div style="color: #F7D774; font-size: 1.65rem; font-weight: 900; line-height: 1.1;">{pct_default:.1f}%</div>
                    <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">incumple cuota</div>
                </div>
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18); min-height: 112px;">
                    <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Uso interno</div>
                    <div style="color: #00FFCC; font-size: 1.35rem; font-weight: 900; line-height: 1.1;">Filtro</div>
                    <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">para crédito vivienda</div>
                </div>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Distribución gráfica de default
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(17, 25, 40, 0.86), rgba(15, 23, 42, 0.74)); border: 1px solid rgba(255,255,255,0.09); box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.35rem; margin-bottom: 1rem;">
                <div style="display: inline-flex; padding: 0.32rem 0.76rem; border-radius: 999px; background: rgba(247, 215, 116, 0.10); border: 1px solid rgba(247, 215, 116, 0.26); color: #F7D774; font-size: 0.84rem; font-weight: 800; margin-bottom: 0.70rem;">
                    Evidencia del riesgo
                </div>
                <h2 style="margin: 0; color: #F8FAFC; font-size: 1.52rem; font-weight: 900; letter-spacing: -0.045rem;">
                    ¿Por qué estudiar el comportamiento crediticio?
                </h2>
                <p style="margin-top: 0.62rem; margin-bottom: 0; color: #94A3B8; font-size: 0.98rem; line-height: 1.68; max-width: 960px;">
                    No todos los prospectos tienen el mismo nivel de riesgo. En la base histórica, una parte relevante de clientes incumple el pago de la siguiente cuota. Esa proporción justifica construir un filtro predictivo antes de comprometer recursos en una operación inmobiliaria internacional.
                </p>
            </div>
            """
        )

        df_distribucion_default = pd.DataFrame(
            {
                "Estado": [
                    "Paga próxima cuota",
                    "Entra en default"
                ],
                "Clientes": [
                    clientes_no_default,
                    clientes_default
                ],
                "Porcentaje": [
                    pct_no_default,
                    pct_default
                ]
            }
        )

        fig_default = px.pie(
            df_distribucion_default,
            names="Estado",
            values="Clientes",
            hole=0.62,
            color="Estado",
            color_discrete_map={
                "Paga próxima cuota": "#00FFCC",
                "Entra en default": "#F7D774"
            }
        )

        fig_default.update_traces(
            textposition="outside",
            textinfo="label+percent",
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Clientes: %{value:,}<br>"
                "Participación: %{percent}<br>"
                "<extra></extra>"
            ),
            marker=dict(
                line=dict(
                    color="rgba(15,23,42,1)",
                    width=3
                )
            )
        )

        fig_default.update_layout(
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#F8FAFC",
                family="Inter, Arial",
                size=14
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.08,
                xanchor="center",
                x=0.5,
                font=dict(
                    color="#CBD5E1",
                    size=13
                )
            ),
            margin=dict(l=20, r=20, t=20, b=60),
            annotations=[
                dict(
                    text=f"<b>{pct_default:.1f}%</b><br>default",
                    x=0.5,
                    y=0.5,
                    font=dict(
                        size=22,
                        color="#F7D774",
                        family="Inter, Arial"
                    ),
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            fig_default,
            use_container_width=True,
            config={
                "displayModeBar": False,
                "displaylogo": False
            }
        )

        # ----------------------------------------------------------------------
        # Lectura de variables del modelo
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 0.95rem; margin-top: 1.2rem;">
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1.1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                    <div style="color: #F7D774; font-weight: 900; margin-bottom: 0.35rem;">LIMIT_BAL</div>
                    <p style="color: #94A3B8; font-size: 0.9rem; line-height: 1.55; margin: 0;">Monto de crédito concedido. Ayuda a ubicar el tamaño de la exposición financiera antes de revisar una solicitud mayor.</p>
                </div>
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1.1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                    <div style="color: #F7D774; font-weight: 900; margin-bottom: 0.35rem;">PAY_0 a PAY_6</div>
                    <p style="color: #94A3B8; font-size: 0.9rem; line-height: 1.55; margin: 0;">Historial de pago reciente. Si el cliente ya viene retrasado, la solicitud de vivienda no debería avanzar sin revisar el caso.</p>
                </div>
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1.1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                    <div style="color: #F7D774; font-weight: 900; margin-bottom: 0.35rem;">BILL_AMT1 a BILL_AMT6</div>
                    <p style="color: #94A3B8; font-size: 0.9rem; line-height: 1.55; margin: 0;">Saldos facturados durante seis meses. Permiten ver si la deuda aumenta, se estabiliza o empieza a presionar la capacidad de pago.</p>
                </div>
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1.1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                    <div style="color: #F7D774; font-weight: 900; margin-bottom: 0.35rem;">PAY_AMT1 a PAY_AMT6</div>
                    <p style="color: #94A3B8; font-size: 0.9rem; line-height: 1.55; margin: 0;">Pagos realizados. Para un crédito de vivienda, no basta con intención de pago: el historial debe mostrar capacidad real.</p>
                </div>
            </div>
            """
        )

        render_html(
            """
            <div style="padding: 1.25rem 1.35rem; border-radius: 22px; background: linear-gradient(145deg, rgba(236,72,153,0.08), rgba(247,215,116,0.07)); border: 1px solid rgba(247,215,116,0.22); border-left: 6px solid #F7D774; margin-top: 1.25rem; box-shadow: 0 12px 34px rgba(0,0,0,0.22);">
                <div style="color: #F7D774; font-size: 0.86rem; font-weight: 900; text-transform: uppercase; letter-spacing: 0.08rem; margin-bottom: 0.45rem;">
                    Aviso legal de Saul Goodman & Associates
                </div>
                <p style="color: #CBD5E1; font-size: 0.92rem; line-height: 1.62; margin: 0;">
                    Este módulo no sustituye el análisis financiero formal. Funciona como filtro interno para priorizar expedientes: si el modelo detecta alto riesgo de incumplimiento en la próxima cuota, el caso debe revisarse antes de avanzar hacia una oferta de crédito de vivienda.
                </p>
            </div>
            """
        )

        render_html(
            """
            <div style="padding: 1.25rem 1.35rem; border-radius: 22px; background: linear-gradient(145deg, rgba(0,255,204,0.08), rgba(59,130,246,0.07)); border: 1px solid rgba(0,255,204,0.18); border-left: 6px solid #00FFCC; margin-top: 1.1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.22);">
                <strong style="color: #00FFCC;">Próximo paso:</strong>
                <span style="color: #CBD5E1;"> entra a <em>Predicción de default</em>, diligencia el perfil financiero del comprador internacional y revisa si el caso parece solvente o si necesita una conversación seria antes de hablar de crédito de vivienda.</span>
            </div>
            """
        )






# ==============================================================================
# 8. FORMULARIO DE REGRESIÓN
# ==============================================================================

@st.cache_data
def cargar_zipcodes_regresion():
    df_zip = pd.read_csv(DATA_REGRESSION_PATH, usecols=["zipcode"])

    zipcodes = (
        df_zip["zipcode"]
        .dropna()
        .astype(int)
        .sort_values()
        .unique()
        .tolist()
    )

    return zipcodes


MAPA_NOMBRES_REGRESION = {
    "bedrooms": "Habitaciones",
    "bathrooms": "Baños",
    "sqft_living": "Área habitable total",
    "sqft_lot": "Área del lote",
    "floors": "Pisos",
    "waterfront": "Frente al agua",
    "view": "Vista",
    "condition": "Condición",
    "grade": "Calidad",
    "sqft_above": "Área sobre suelo",
    "sqft_basement": "Área sótano",
    "yr_built": "Año construcción",
    "zipcode": "Código postal",
    "lat": "Latitud",
    "long": "Longitud",
    "sqft_living15": "Área vecindario",
    "sqft_lot15": "Lote vecindario",
    "sale_year": "Año de venta",
    "sale_month": "Mes de venta",
    "is_renovated": "Renovada",
    "years_since_renovation": "Años desde renovación",
    "otros": "Otros factores del modelo"
}


VARIABLES_ORIGINALES_REGRESION = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "zipcode",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "sale_year",
    "sale_month",
    "is_renovated",
    "years_since_renovation"
]


def limpiar_nombre_variable_regresion(nombre_variable):
    nombre = str(nombre_variable)

    for prefijo in ["num__", "cat__", "remainder__"]:
        nombre = nombre.replace(prefijo, "")

    return nombre


def normalizar_categoria_shap(valor):
    try:
        valor_float = float(valor)

        if valor_float.is_integer():
            return {
                str(int(valor_float)),
                str(valor_float),
                f"{valor_float:.1f}",
                f"{valor_float:.0f}"
            }

        return {
            str(valor_float),
            f"{valor_float:.1f}",
            f"{valor_float:.2f}",
            f"{valor_float:.4f}"
        }

    except Exception:
        valor_str = str(valor).strip()
        return {
            valor_str,
            valor_str.replace(".0", "")
        }


def extraer_info_feature_transformada(nombre_transformado, columnas_originales):
    nombre = limpiar_nombre_variable_regresion(nombre_transformado)

    if nombre in columnas_originales:
        return {
            "variable_original": nombre,
            "tipo": "original",
            "categoria": None,
            "nombre_limpio": nombre
        }

    for columna in sorted(columnas_originales, key=len, reverse=True):
        posibles_prefijos = [
            f"{columna}_",
            f"{columna}=",
            f"{columna}[",
            f"{columna}__"
        ]

        for prefijo in posibles_prefijos:
            if nombre.startswith(prefijo):
                categoria = nombre[len(prefijo):]

                if prefijo.endswith("[") and categoria.endswith("]"):
                    categoria = categoria[:-1]

                return {
                    "variable_original": columna,
                    "tipo": "onehot",
                    "categoria": categoria,
                    "nombre_limpio": nombre
                }

    return {
        "variable_original": "otros",
        "tipo": "otro",
        "categoria": None,
        "nombre_limpio": nombre
    }


def nombre_legible_regresion(nombre_variable):
    nombre_limpio = limpiar_nombre_variable_regresion(nombre_variable)
    return MAPA_NOMBRES_REGRESION.get(nombre_limpio, nombre_limpio)


def formatear_valor_regresion(nombre_variable, valor):
    nombre_limpio = limpiar_nombre_variable_regresion(nombre_variable)

    if nombre_limpio == "otros":
        return "Variables transformadas"

    try:
        valor_float = float(valor)
    except Exception:
        return str(valor)

    if nombre_limpio in ["waterfront", "is_renovated"]:
        return "Sí" if int(round(valor_float)) == 1 else "No"

    if nombre_limpio in ["lat", "long"]:
        return f"{valor_float:.4f}"

    if nombre_limpio in [
        "sqft_living",
        "sqft_lot",
        "sqft_above",
        "sqft_basement",
        "sqft_living15",
        "sqft_lot15"
    ]:
        return f"{valor_float:,.0f} sqft"

    if nombre_limpio in [
        "bedrooms",
        "condition",
        "grade",
        "yr_built",
        "zipcode",
        "sale_year",
        "sale_month",
        "years_since_renovation"
    ]:
        return f"{valor_float:,.0f}"

    if nombre_limpio in ["bathrooms", "floors"]:
        return f"{valor_float:.2f}".rstrip("0").rstrip(".")

    return f"{valor_float:,.2f}"


def formatear_dinero(valor):
    if valor >= 0:
        return f"+${valor:,.0f}"

    return f"-${abs(valor):,.0f}"


def ajustar_bathrooms_al_valor_valido(valor_ingresado):
    valor_ajustado = round(valor_ingresado * 4) / 4
    valor_ajustado = max(0.0, min(8.0, valor_ajustado))

    return valor_ajustado


def calcular_shap_regresion(modelo, input_df):
    import shap

    modelo_base = modelo
    X_shap = input_df.copy()
    nombres_features = list(input_df.columns)

    if hasattr(modelo, "named_steps"):
        pasos = list(modelo.named_steps.items())
        modelo_base = pasos[-1][1]

        for _, paso in pasos[:-1]:
            X_shap = paso.transform(X_shap)

            if hasattr(paso, "get_feature_names_out"):
                try:
                    nombres_features = list(paso.get_feature_names_out(nombres_features))
                except Exception:
                    try:
                        nombres_features = list(paso.get_feature_names_out())
                    except Exception:
                        pass

    if hasattr(X_shap, "toarray"):
        X_shap = X_shap.toarray()

    explainer = shap.TreeExplainer(modelo_base)
    valores_shap = explainer.shap_values(X_shap)

    if isinstance(valores_shap, list):
        valores_shap = valores_shap[0]

    valores_shap = np.asarray(valores_shap)

    if valores_shap.ndim == 1:
        aportes = valores_shap
    else:
        aportes = valores_shap[0]

    base_value = explainer.expected_value

    if isinstance(base_value, (list, tuple, np.ndarray)):
        base_value = float(np.asarray(base_value).ravel()[0])
    else:
        base_value = float(base_value)

    cantidad = min(len(aportes), len(nombres_features))
    aportes = aportes[:cantidad]
    nombres_features = nombres_features[:cantidad]

    registros_detalle = []

    for i, nombre_transformado in enumerate(nombres_features):
        info_feature = extraer_info_feature_transformada(
            nombre_transformado,
            list(input_df.columns)
        )

        variable_original = info_feature["variable_original"]
        tipo_feature = info_feature["tipo"]
        categoria_feature = info_feature["categoria"]
        nombre_limpio = info_feature["nombre_limpio"]

        if variable_original in input_df.columns:
            valor_original = input_df.iloc[0][variable_original]
        else:
            valor_original = "Variables transformadas"

        # Por defecto, una variable transformada se agrupa en "Otros".
        # Solo se asigna a una variable del formulario cuando corresponde
        # directamente al valor ingresado por el usuario.
        grupo_grafica = "otros"

        if tipo_feature == "onehot":
            categorias_posibles = normalizar_categoria_shap(categoria_feature)
            valor_original_posible = normalizar_categoria_shap(valor_original)
            esta_activa = len(categorias_posibles.intersection(valor_original_posible)) > 0

            valor_elegido = "1" if esta_activa else "0"
            categoria_mostrada = str(categoria_feature)

            if variable_original == "zipcode":
                variable_detalle = f"Código postal = {categoria_mostrada}"
                valor_grafica = formatear_valor_regresion("zipcode", valor_original)
            else:
                variable_detalle = (
                    f"{MAPA_NOMBRES_REGRESION.get(variable_original, variable_original)} = "
                    f"{categoria_mostrada}"
                )
                valor_grafica = formatear_valor_regresion(variable_original, valor_original)

            # La categoría activa sí representa el valor elegido en el formulario.
            # Las categorías inactivas, por ejemplo todos los zipcodes que quedan
            # en 0 después del one-hot encoding, no se muestran una por una en la
            # cascada; su efecto conjunto va a "Otros factores del modelo".
            if esta_activa and variable_original in VARIABLES_ORIGINALES_REGRESION:
                grupo_grafica = variable_original

        elif tipo_feature == "original":
            valor_elegido = formatear_valor_regresion(variable_original, valor_original)
            categoria_mostrada = ""
            variable_detalle = MAPA_NOMBRES_REGRESION.get(variable_original, variable_original)
            valor_grafica = valor_elegido

            if variable_original in VARIABLES_ORIGINALES_REGRESION:
                grupo_grafica = variable_original

        else:
            valor_elegido = "Valor transformado"
            categoria_mostrada = ""
            variable_detalle = nombre_limpio
            valor_grafica = "Variables internas"
            grupo_grafica = "otros"

        registros_detalle.append(
            {
                "Variable técnica": nombre_limpio,
                "Variable original": variable_original,
                "Grupo gráfico": grupo_grafica,
                "Variable": variable_detalle,
                "Categoría": categoria_mostrada,
                "Valor elegido": valor_elegido,
                "Valor gráfico": valor_grafica,
                "Aporte al precio": float(aportes[i])
            }
        )

    df_detalle = pd.DataFrame(registros_detalle)

    df_detalle["Aporte absoluto"] = df_detalle["Aporte al precio"].abs()
    df_detalle["Dirección"] = np.where(
        df_detalle["Aporte al precio"] >= 0,
        "Aumenta el precio",
        "Disminuye el precio"
    )
    df_detalle["Aporte mostrado"] = df_detalle["Aporte al precio"].map(formatear_dinero)

    orden_formulario = {
        variable: posicion
        for posicion, variable in enumerate(VARIABLES_ORIGINALES_REGRESION + ["otros"])
    }

    df_detalle["Orden formulario"] = df_detalle["Variable original"].map(
        lambda x: orden_formulario.get(x, len(orden_formulario))
    )

    df_detalle = df_detalle.sort_values(
        ["Orden formulario", "Aporte absoluto"],
        ascending=[True, False]
    ).reset_index(drop=True)

    # ----------------------------------------------------------------------
    # Resumen para la gráfica:
    # - Se muestran todas las variables originales del formulario.
    # - En zipcode, solo se asigna al formulario la categoría activa.
    # - Los demás zipcodes en 0, junto con cualquier otra columna interna
    #   del pipeline, se agregan en "Otros factores del modelo".
    # ----------------------------------------------------------------------

    registros_grafica = []

    for variable in VARIABLES_ORIGINALES_REGRESION:
        df_variable = df_detalle[df_detalle["Grupo gráfico"] == variable].copy()

        aporte_total = 0.0

        if not df_variable.empty:
            aporte_total = float(df_variable["Aporte al precio"].sum())

        if variable == "zipcode":
            valor_mostrado = formatear_valor_regresion(
                "zipcode",
                input_df.iloc[0]["zipcode"]
            )
            nombre_mostrado = "Código postal elegido"

        else:
            valor_mostrado = formatear_valor_regresion(
                variable,
                input_df.iloc[0][variable]
            )
            nombre_mostrado = MAPA_NOMBRES_REGRESION.get(variable, variable)

        registros_grafica.append(
            {
                "Variable técnica": variable,
                "Variable": nombre_mostrado,
                "Valor elegido": valor_mostrado,
                "Aporte al precio": aporte_total
            }
        )

    df_otros = df_detalle[df_detalle["Grupo gráfico"] == "otros"].copy()

    if not df_otros.empty:
        registros_grafica.append(
            {
                "Variable técnica": "otros",
                "Variable": "Otros factores del modelo",
                "Valor elegido": f"{df_otros.shape[0]} variables agrupadas",
                "Aporte al precio": float(df_otros["Aporte al precio"].sum())
            }
        )

    df_grafica = pd.DataFrame(registros_grafica)

    df_grafica["Aporte absoluto"] = df_grafica["Aporte al precio"].abs()
    df_grafica["Dirección"] = np.where(
        df_grafica["Aporte al precio"] >= 0,
        "Aumenta el precio",
        "Disminuye el precio"
    )
    df_grafica["Aporte mostrado"] = df_grafica["Aporte al precio"].map(formatear_dinero)
    df_grafica["Orden formulario"] = df_grafica["Variable técnica"].map(
        lambda x: orden_formulario.get(x, len(orden_formulario))
    )

    df_grafica = df_grafica.sort_values("Orden formulario").reset_index(drop=True)

    return base_value, df_grafica, df_detalle


def crear_grafica_cascada_shap(base_value, df_shap_grafica, prediccion):
    import plotly.graph_objects as go

    df_plot = df_shap_grafica.copy()

    etiquetas = (
        df_plot["Variable"]
        + "<br><span style='font-size:11px;color:#94A3B8;'>"
        + df_plot["Valor elegido"].astype(str)
        + "</span>"
    ).tolist()

    medidas = ["absolute"] + ["relative"] * len(df_plot) + ["total"]
    x_valores = ["Valor base"] + etiquetas + ["Precio estimado"]
    y_valores = [base_value] + df_plot["Aporte al precio"].tolist() + [0]

    textos = (
        [f"${base_value:,.0f}"]
        + df_plot["Aporte al precio"].map(formatear_dinero).tolist()
        + [f"${prediccion:,.0f}"]
    )

    hover_textos = (
        [f"Valor base del modelo: ${base_value:,.0f}"]
        + df_plot["Aporte al precio"].map(lambda x: f"Aporte: {formatear_dinero(x)}").tolist()
        + [f"Precio estimado: ${prediccion:,.0f}"]
    )

    fig = go.Figure(
        go.Waterfall(
            name="SHAP",
            orientation="v",
            measure=medidas,
            x=x_valores,
            y=y_valores,
            text=textos,
            textposition="outside",
            customdata=hover_textos,
            connector={
                "line": {
                    "color": "rgba(148, 163, 184, 0.35)",
                    "width": 1
                }
            },
            increasing={
                "marker": {
                    "color": "rgba(0, 255, 204, 0.86)",
                    "line": {
                        "color": "rgba(0, 255, 204, 1)",
                        "width": 1
                    }
                }
            },
            decreasing={
                "marker": {
                    "color": "rgba(247, 215, 116, 0.90)",
                    "line": {
                        "color": "rgba(247, 215, 116, 1)",
                        "width": 1
                    }
                }
            },
            totals={
                "marker": {
                    "color": "rgba(59, 130, 246, 0.88)",
                    "line": {
                        "color": "rgba(59, 130, 246, 1)",
                        "width": 1
                    }
                }
            },
            hovertemplate=(
                "<b>%{x}</b><br>"
                "%{customdata}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=720,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.28)",
        font=dict(
            color="#F8FAFC",
            family="Inter, Arial"
        ),
        margin=dict(l=20, r=20, t=30, b=155),
        xaxis=dict(
            tickangle=-35,
            tickfont=dict(size=10, color="#CBD5E1")
        ),
        yaxis=dict(
            title="Aporte al precio estimado",
            tickprefix="$",
            tickformat=",.0f",
            gridcolor="rgba(148,163,184,0.12)",
            zerolinecolor="rgba(248,250,252,0.25)"
        ),
        showlegend=False
    )

    return fig


def formulario_regresion():
    render_html(
        """
        <div class="map-intro-card" style="margin-top: 0;">
            <div class="map-intro-kicker">Dunphy Price Engine</div>
            <h2>Predicción de precio de vivienda</h2>
            <p>Simula una propiedad dentro del dominio observado en King County. Los rangos del formulario se ajustan a la base completa procesada usada para el modelado, de modo que el modelo reciba valores coherentes con los datos que aprendió.</p>
        </div>
        """
    )

    zipcodes_disponibles = cargar_zipcodes_regresion()

    if 98103 in zipcodes_disponibles:
        indice_zipcode = zipcodes_disponibles.index(98103)
    else:
        indice_zipcode = 0

    col1, col2, col3 = st.columns(3)

    with col1:
        bedrooms = st.number_input(
            "Habitaciones",
            min_value=0,
            max_value=11,
            value=3,
            step=1
        )

        bathrooms_ingresado = st.number_input(
            "Baños",
            min_value=0.0,
            max_value=10.0,
            value=2.0,
            step=0.01
        )

        bathrooms = ajustar_bathrooms_al_valor_valido(bathrooms_ingresado)

        if bathrooms_ingresado > 8.0:
            st.warning(
                "El rango observado en la base procesada llega hasta 8 baños. "
                "Para la predicción se usará 8.0."
            )

        elif abs(bathrooms - bathrooms_ingresado) > 1e-9:
            st.info(
                f"El valor ingresado para baños se ajustará a {bathrooms:.2f}, "
                "que es el valor permitido más cercano."
            )

        sqft_lot = st.number_input(
            "Área del lote (sqft)",
            min_value=520,
            max_value=1651359,
            value=7500,
            step=100,
            help="Tamaño total del terreno o parcela donde está ubicada la vivienda, medido en pies cuadrados."
        )

        floors = st.selectbox(
            "Pisos",
            [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            index=0
        )

        waterfront = st.selectbox(
            "Frente al agua",
            ["No", "Sí"]
        )

        view = st.slider(
            "Calidad de la vista",
            min_value=0,
            max_value=4,
            value=0
        )

    with col2:
        condition = st.slider(
            "Condición general",
            min_value=1,
            max_value=5,
            value=3
        )

        grade = st.slider(
            "Calidad de construcción (grade)",
            min_value=1,
            max_value=13,
            value=7
        )

        sqft_above = st.number_input(
            "Área sobre nivel del suelo (sqft)",
            min_value=290,
            max_value=9410,
            value=1800,
            step=50,
            help="Parte del área habitable que está por encima del nivel del suelo."
        )

        max_sqft_basement = min(4820, max(0, 13540 - int(sqft_above)))

        sqft_basement = st.number_input(
            "Área de sótano (sqft)",
            min_value=0,
            max_value=max_sqft_basement,
            value=min(200, max_sqft_basement),
            step=50,
            help="Parte del área habitable ubicada en el sótano."
        )

        sqft_living = int(sqft_above + sqft_basement)

        sqft_living = st.number_input(
            "Área habitable total (sqft)",
            min_value=290,
            max_value=13540,
            value=sqft_living,
            step=50,
            disabled=True,
            help="Área interior habitable total. Corresponde exactamente a la suma del área sobre el suelo y el área de sótano."
        )

        st.caption(
            "área habitable total = área sobre el suelo + área de sótano."
        )

        yr_built = st.number_input(
            "Año de construcción",
            min_value=1900,
            max_value=2015,
            value=1980,
            step=1
        )

    with col3:
        zipcode = st.selectbox(
            "Código postal",
            options=zipcodes_disponibles,
            index=indice_zipcode
        )

        lat = st.number_input(
            "Latitud",
            min_value=47.1559,
            max_value=47.7776,
            value=47.6000,
            step=0.0001,
            format="%.4f"
        )

        long = st.number_input(
            "Longitud",
            min_value=-122.5190,
            max_value=-121.3150,
            value=-122.3000,
            step=0.0001,
            format="%.4f"
        )

        sqft_living15 = st.number_input(
            "Área habitable vecindario (sqft_living15)",
            min_value=399,
            max_value=6210,
            value=1900,
            step=50,
            help="Área habitable promedio o de referencia de las viviendas cercanas más comparables, medida en pies cuadrados."
        )

        sqft_lot15 = st.number_input(
            "Área lote vecindario (sqft_lot15)",
            min_value=651,
            max_value=871200,
            value=7500,
            step=100,
            help="Área de lote promedio o de referencia de las viviendas cercanas más comparables, medida en pies cuadrados."
        )

        sale_year = st.selectbox(
            "Año de venta",
            [2014, 2015],
            index=0
        )

        sale_month = st.slider(
            "Mes de venta",
            min_value=1,
            max_value=12,
            value=6
        )

    st.markdown("### Información de renovación")

    col4, col5 = st.columns(2)

    with col4:
        renovada = st.selectbox(
            "¿La vivienda fue renovada?",
            ["No", "Sí"]
        )

    with col5:
        if renovada == "Sí":
            yr_renovated = st.number_input(
                "Año de renovación",
                min_value=1934,
                max_value=sale_year,
                value=min(2005, sale_year),
                step=1
            )
        else:
            yr_renovated = 0
            st.info("Si marcas la vivienda como renovada, aquí aparecerá el año de renovación.")

    submitted = st.button("Predecir precio")

    if submitted:
        is_renovated = 1 if renovada == "Sí" else 0
        years_since_renovation = sale_year - yr_renovated if yr_renovated > 0 else 0

        datos = {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": 1 if waterfront == "Sí" else 0,
            "view": view,
            "condition": condition,
            "grade": grade,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "yr_built": yr_built,
            "zipcode": zipcode,
            "lat": lat,
            "long": long,
            "sqft_living15": sqft_living15,
            "sqft_lot15": sqft_lot15,
            "sale_year": sale_year,
            "sale_month": sale_month,
            "is_renovated": is_renovated,
            "years_since_renovation": years_since_renovation
        }

        input_df = pd.DataFrame([datos])
        input_df = input_df[features_regression]

        prediccion = modelo_regresion.predict(input_df)[0]

        render_html(
            f"""
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(0,255,204,0.10), rgba(59,130,246,0.08)); border: 1px solid rgba(0,255,204,0.24); border-left: 6px solid #00FFCC; box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.25rem; margin-bottom: 1rem;">
                <div style="color: #00FFCC; font-size: 0.84rem; font-weight: 900; text-transform: uppercase; letter-spacing: 0.08rem; margin-bottom: 0.45rem;">
                    Predicción generada correctamente
                </div>
                <div style="font-size: 2.25rem; font-weight: 900; color: #F8FAFC; letter-spacing: -0.055rem; line-height: 1;">
                    ${prediccion:,.0f}
                </div>
                <p style="color: #94A3B8; margin-top: 0.65rem; margin-bottom: 0; line-height: 1.6;">
                    Precio estimado por el modelo XGBoost para la vivienda simulada.
                </p>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Interpretabilidad local con SHAP
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(17, 25, 40, 0.86), rgba(15, 23, 42, 0.74)); border: 1px solid rgba(255,255,255,0.09); box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.35rem; margin-bottom: 1rem;">
                <div style="display: inline-flex; padding: 0.32rem 0.76rem; border-radius: 999px; background: rgba(0,255,204,0.10); border: 1px solid rgba(0,255,204,0.22); color: #00FFCC; font-size: 0.84rem; font-weight: 800; margin-bottom: 0.70rem;">
                    Explicación local con SHAP
                </div>
                <h2 style="margin: 0; color: #F8FAFC; font-size: 1.52rem; font-weight: 900; letter-spacing: -0.045rem;">
                    ¿Qué características suben o bajan el precio?
                </h2>
                <p style="margin-top: 0.62rem; margin-bottom: 0; color: #94A3B8; font-size: 0.98rem; line-height: 1.68; max-width: 960px;">
                    SHAP descompone la predicción en aportes individuales. La cascada muestra las variables del formulario y agrega en <strong>Otros factores del modelo</strong> las columnas internas del pipeline que no corresponden directamente al valor elegido, como los demás códigos postales que quedan en 0 después de la codificación. La tabla completa conserva todas las variables transformadas, incluidas todas las columnas asociadas al código postal.
                </p>
            </div>
            """
        )

        try:
            with st.spinner("Calculando explicación SHAP de la predicción..."):
                base_value, df_shap_grafica, df_shap_detalle = calcular_shap_regresion(
                    modelo_regresion,
                    input_df
                )

            aporte_neto = df_shap_grafica["Aporte al precio"].sum()

            col_base, col_efecto, col_final = st.columns(3)

            with col_base:
                st.metric(
                    "Valor base del modelo",
                    f"${base_value:,.0f}"
                )

            with col_efecto:
                st.metric(
                    "Efecto neto de la vivienda",
                    f"{'+' if aporte_neto >= 0 else '-'}${abs(aporte_neto):,.0f}"
                )

            with col_final:
                st.metric(
                    "Precio explicado",
                    f"${base_value + aporte_neto:,.0f}"
                )

            top_shap = df_shap_grafica.sort_values("Aporte absoluto", ascending=False).head(6).copy()

            tarjetas_shap = ""

            for _, row in top_shap.iterrows():
                color_aporte = "#00FFCC" if row["Aporte al precio"] >= 0 else "#F7D774"
                texto_direccion = "Aumenta" if row["Aporte al precio"] >= 0 else "Disminuye"

                tarjetas_shap += f"""
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(255,255,255,0.09); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                    <div style="display: flex; justify-content: space-between; gap: 0.7rem; align-items: flex-start;">
                        <div>
                            <div style="color: #F8FAFC; font-weight: 900; font-size: 0.95rem;">{row["Variable"]}</div>
                            <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.2rem;">{row["Valor elegido"]}</div>
                        </div>
                        <div style="color: {color_aporte}; font-weight: 900; font-size: 0.95rem; white-space: nowrap;">{row["Aporte mostrado"]}</div>
                    </div>
                    <div style="margin-top: 0.75rem; color: {color_aporte}; font-size: 0.78rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.07rem;">
                        {texto_direccion} el precio
                    </div>
                </div>
                """

            render_html(
                f"""
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(245px, 1fr)); gap: 0.95rem; margin-top: 1.1rem; margin-bottom: 1.25rem;">
                    {tarjetas_shap}
                </div>
                """
            )

            fig_shap = crear_grafica_cascada_shap(
                base_value,
                df_shap_grafica,
                prediccion
            )

            st.plotly_chart(
                fig_shap,
                use_container_width=True,
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"]
                }
            )

            df_shap_detalle_tabla = df_shap_detalle[
                [
                    "Variable técnica",
                    "Variable original",
                    "Variable",
                    "Valor elegido",
                    "Dirección",
                    "Aporte mostrado"
                ]
            ].rename(
                columns={
                    "Aporte mostrado": "Aporte al precio estimado"
                }
            )

            with st.expander("Ver detalle completo de todas las variables transformadas"):
                st.dataframe(
                    df_shap_detalle_tabla,
                    use_container_width=True,
                    hide_index=True
                )

        except ModuleNotFoundError:
            st.warning(
                "Para activar la explicación SHAP instala la librería con: pip install shap"
            )

        except Exception as e:
            st.info(
                "La predicción fue generada correctamente, pero no fue posible calcular la explicación SHAP para este modelo."
            )
            st.caption(str(e))

        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True
            )





# ==============================================================================
# 9. FORMULARIO DE CLASIFICACIÓN
# ==============================================================================

DATA_CLASSIFICATION_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_clasificacion.csv"

FEATURES_CLASSIFICATION_APP_ORIG = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_1",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6"
]


MAPA_NOMBRES_CLASIFICACION = {
    "LIMIT_BAL": "Límite de crédito",
    "SEX": "Sexo",
    "EDUCATION": "Educación",
    "MARRIAGE": "Estado civil",
    "AGE": "Edad",
    "PAY_1": "Pago septiembre",
    "PAY_2": "Pago agosto",
    "PAY_3": "Pago julio",
    "PAY_4": "Pago junio",
    "PAY_5": "Pago mayo",
    "PAY_6": "Pago abril",
    "BILL_AMT1": "Factura septiembre",
    "BILL_AMT2": "Factura agosto",
    "BILL_AMT3": "Factura julio",
    "BILL_AMT4": "Factura junio",
    "BILL_AMT5": "Factura mayo",
    "BILL_AMT6": "Factura abril",
    "PAY_AMT1": "Pago realizado septiembre",
    "PAY_AMT2": "Pago realizado agosto",
    "PAY_AMT3": "Pago realizado julio",
    "PAY_AMT4": "Pago realizado junio",
    "PAY_AMT5": "Pago realizado mayo",
    "PAY_AMT6": "Pago realizado abril",
    "otros": "Otros factores del pipeline"
}


MAPA_SEX = {
    1: "Masculino",
    2: "Femenino"
}


MAPA_EDUCATION = {
    1: "Posgrado",
    2: "Universidad",
    3: "Bachillerato",
    4: "Otros"
}


MAPA_MARRIAGE = {
    1: "Casado",
    2: "Soltero",
    3: "Otros"
}


MAPA_PAY_STATUS = {
    -2: "Sin consumo / inactividad",
    -1: "Pago total",
    0: "Pago mínimo o crédito rotativo",
    1: "1 mes de retraso",
    2: "2 meses de retraso",
    3: "3 meses de retraso",
    4: "4 meses de retraso",
    5: "5 meses de retraso",
    6: "6 meses de retraso",
    7: "7 meses de retraso",
    8: "8 meses de retraso"
}


@st.cache_data
def cargar_base_clasificacion_procesada():
    df = pd.read_csv(DATA_CLASSIFICATION_PATH)
    df = df.copy()

    if "ID" in df.columns:
        df.drop(columns=["ID"], inplace=True)

    if "default.payment.next.month" in df.columns:
        df.rename(columns={"default.payment.next.month": "default_payment"}, inplace=True)

    if "PAY_0" in df.columns:
        df.rename(columns={"PAY_0": "PAY_1"}, inplace=True)

    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].replace([0, 5, 6], 4)

    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].replace(0, 3)

    return df


@st.cache_data
def cargar_metadata_clasificacion():
    try:
        df = cargar_base_clasificacion_procesada()
        X = df.drop(columns=["default_payment"], errors="ignore")

        rangos = {}

        for columna in FEATURES_CLASSIFICATION_APP_ORIG:
            if columna in X.columns:
                minimo = int(np.floor(pd.to_numeric(X[columna], errors="coerce").min()))
                maximo = int(np.ceil(pd.to_numeric(X[columna], errors="coerce").max()))
                rangos[columna] = {
                    "min": minimo,
                    "max": maximo
                }

        opciones = {}

        for columna in ["SEX", "EDUCATION", "MARRIAGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
            if columna in X.columns:
                opciones[columna] = (
                    pd.to_numeric(X[columna], errors="coerce")
                    .dropna()
                    .astype(int)
                    .sort_values()
                    .unique()
                    .tolist()
                )

        if "default_payment" in df.columns:
            total_clientes = int(df.shape[0])
            clientes_default = int((df["default_payment"] == 1).sum())
            clientes_no_default = int((df["default_payment"] == 0).sum())
        else:
            total_clientes = 30000
            clientes_default = 6636
            clientes_no_default = 23364

    except Exception:
        rangos = {
            "LIMIT_BAL": {"min": 10000, "max": 1000000},
            "AGE": {"min": 21, "max": 79},
            "BILL_AMT1": {"min": -165580, "max": 964511},
            "BILL_AMT2": {"min": -69777, "max": 983931},
            "BILL_AMT3": {"min": -157264, "max": 1664089},
            "BILL_AMT4": {"min": -170000, "max": 891586},
            "BILL_AMT5": {"min": -81334, "max": 927171},
            "BILL_AMT6": {"min": -339603, "max": 961664},
            "PAY_AMT1": {"min": 0, "max": 873552},
            "PAY_AMT2": {"min": 0, "max": 1684259},
            "PAY_AMT3": {"min": 0, "max": 896040},
            "PAY_AMT4": {"min": 0, "max": 621000},
            "PAY_AMT5": {"min": 0, "max": 426529},
            "PAY_AMT6": {"min": 0, "max": 528666}
        }

        opciones = {
            "SEX": [1, 2],
            "EDUCATION": [1, 2, 3, 4],
            "MARRIAGE": [1, 2, 3],
            "PAY_1": [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
            "PAY_2": [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
            "PAY_3": [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
            "PAY_4": [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
            "PAY_5": [-2, -1, 0, 2, 3, 4, 5, 6, 7, 8],
            "PAY_6": [-2, -1, 0, 2, 3, 4, 5, 6, 7, 8]
        }

        total_clientes = 30000
        clientes_default = 6636
        clientes_no_default = 23364

    return {
        "rangos": rangos,
        "opciones": opciones,
        "total_clientes": total_clientes,
        "clientes_default": clientes_default,
        "clientes_no_default": clientes_no_default
    }


def valor_en_rango_clasificacion(metadata, variable, valor_defecto):
    minimo = metadata["rangos"][variable]["min"]
    maximo = metadata["rangos"][variable]["max"]

    return int(max(minimo, min(maximo, valor_defecto)))


def limpiar_nombre_variable_clasificacion(nombre_variable):
    nombre = str(nombre_variable)

    for prefijo in [
        "num__",
        "ord__",
        "cat__",
        "remainder__",
        "preprocessing__",
        "preprocessor__"
    ]:
        nombre = nombre.replace(prefijo, "")

    return nombre


def normalizar_categoria_clasificacion(valor):
    try:
        valor_float = float(valor)

        if valor_float.is_integer():
            return {
                str(int(valor_float)),
                str(valor_float),
                f"{valor_float:.0f}",
                f"{valor_float:.1f}"
            }

        return {
            str(valor_float),
            f"{valor_float:.1f}",
            f"{valor_float:.2f}",
            f"{valor_float:.4f}"
        }

    except Exception:
        valor_str = str(valor).strip()
        return {
            valor_str,
            valor_str.replace(".0", "")
        }


def extraer_info_feature_transformada_clasificacion(nombre_transformado, columnas_originales):
    nombre = limpiar_nombre_variable_clasificacion(nombre_transformado)

    if nombre in columnas_originales:
        return {
            "variable_original": nombre,
            "tipo": "original",
            "categoria": None,
            "nombre_limpio": nombre
        }

    for columna in sorted(columnas_originales, key=len, reverse=True):
        posibles_prefijos = [
            f"{columna}_",
            f"{columna}=",
            f"{columna}[",
            f"{columna}__"
        ]

        for prefijo in posibles_prefijos:
            if nombre.startswith(prefijo):
                categoria = nombre[len(prefijo):]

                if prefijo.endswith("[") and categoria.endswith("]"):
                    categoria = categoria[:-1]

                return {
                    "variable_original": columna,
                    "tipo": "onehot",
                    "categoria": categoria,
                    "nombre_limpio": nombre
                }

    return {
        "variable_original": "otros",
        "tipo": "otro",
        "categoria": None,
        "nombre_limpio": nombre
    }


def formatear_valor_clasificacion(nombre_variable, valor):
    nombre_limpio = limpiar_nombre_variable_clasificacion(nombre_variable)

    try:
        valor_float = float(valor)
    except Exception:
        return str(valor)

    valor_int = int(round(valor_float))

    if nombre_limpio == "SEX":
        return MAPA_SEX.get(valor_int, str(valor_int))

    if nombre_limpio == "EDUCATION":
        return MAPA_EDUCATION.get(valor_int, str(valor_int))

    if nombre_limpio == "MARRIAGE":
        return MAPA_MARRIAGE.get(valor_int, str(valor_int))

    if nombre_limpio.startswith("PAY_"):
        return MAPA_PAY_STATUS.get(valor_int, str(valor_int))

    if nombre_limpio in ["LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]:
        return f"NT$ {valor_float:,.0f}"

    if nombre_limpio == "AGE":
        return f"{valor_int} años"

    return f"{valor_float:,.0f}"


def formatear_aporte_riesgo(valor):
    if valor >= 0:
        return f"+{valor:.4f}"

    return f"-{abs(valor):.4f}"


def calcular_factor_odds(valor_shap):
    return float(np.exp(valor_shap))


def formatear_factor_odds(valor_shap):
    factor = calcular_factor_odds(valor_shap)
    return f"×{factor:.3f}"


def interpretar_odds(valor_shap):
    factor = calcular_factor_odds(valor_shap)

    if abs(valor_shap) < 1e-10:
        return "No cambia las odds de default."

    if factor > 1:
        aumento = (factor - 1) * 100
        return (
            f"Multiplica las odds de default por {factor:.3f}; "
            f"aumenta las odds en {aumento:.1f}%."
        )

    reduccion = (1 - factor) * 100
    return (
        f"Multiplica las odds de default por {factor:.3f}; "
        f"reduce las odds en {reduccion:.1f}%."
    )



def log_odds_a_probabilidad(valor_log_odds):
    return float(1 / (1 + np.exp(-valor_log_odds)))


def formatear_probabilidad_desde_log_odds(valor_log_odds):
    return f"{100 * log_odds_a_probabilidad(valor_log_odds):.2f}%"


def formatear_cambio_probabilidad(prob_antes, prob_despues):
    cambio_pp = 100 * (prob_despues - prob_antes)

    if cambio_pp >= 0:
        return f"+{cambio_pp:.2f} pp"

    return f"-{abs(cambio_pp):.2f} pp"


def agregar_probabilidades_secuenciales_shap(df_shap_grafica, base_value):
    df = df_shap_grafica.copy()

    puntaje_actual = float(base_value)

    probabilidades_antes = []
    probabilidades_despues = []
    cambios_probabilidad = []
    interpretaciones_probabilidad = []

    for _, row in df.iterrows():
        aporte = float(row["Aporte al riesgo"])

        prob_antes = log_odds_a_probabilidad(puntaje_actual)

        puntaje_despues = puntaje_actual + aporte
        prob_despues = log_odds_a_probabilidad(puntaje_despues)

        probabilidades_antes.append(f"{100 * prob_antes:.2f}%")
        probabilidades_despues.append(f"{100 * prob_despues:.2f}%")
        cambios_probabilidad.append(formatear_cambio_probabilidad(prob_antes, prob_despues))

        interpretaciones_probabilidad.append(
            f"Arranca en {100 * prob_antes:.2f}% de probabilidad de default; "
            f"después de este aporte queda en {100 * prob_despues:.2f}% "
            f"({formatear_cambio_probabilidad(prob_antes, prob_despues)})."
        )

        puntaje_actual = puntaje_despues

    df["Probabilidad inicial"] = probabilidades_antes
    df["Probabilidad posterior"] = probabilidades_despues
    df["Cambio probabilidad"] = cambios_probabilidad
    df["Interpretación probabilidad"] = interpretaciones_probabilidad

    return df


def construir_tabla_html_odds(df_odds):
    filas = ""

    for _, row in df_odds.iterrows():
        color = "#F7D774" if row["Aporte al riesgo"] >= 0 else "#00FFCC"
        etiqueta = "Aumenta riesgo" if row["Aporte al riesgo"] >= 0 else "Reduce riesgo"

        filas += f"""
        <tr style="border-bottom: 1px solid rgba(255,255,255,0.07);">
            <td style="padding: 0.88rem 0.95rem; color: #F8FAFC; font-size: 0.88rem; font-weight: 800;">{row["Variable"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: #94A3B8; font-size: 0.84rem;">{row["Valor elegido"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: {color}; font-size: 0.88rem; font-weight: 900; white-space: nowrap;">{row["Aporte mostrado"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: #CBD5E1; font-size: 0.88rem; font-weight: 850; white-space: nowrap;">{row["Factor odds"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: {color}; font-size: 0.78rem; font-weight: 900; text-transform: uppercase; letter-spacing: 0.06rem; white-space: nowrap;">{etiqueta}</td>
            <td style="padding: 0.88rem 0.95rem; color: #F8FAFC; font-size: 0.86rem; font-weight: 850; white-space: nowrap;">{row["Probabilidad inicial"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: #F8FAFC; font-size: 0.86rem; font-weight: 850; white-space: nowrap;">{row["Probabilidad posterior"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: {color}; font-size: 0.86rem; font-weight: 900; white-space: nowrap;">{row["Cambio probabilidad"]}</td>
            <td style="padding: 0.88rem 0.95rem; color: #CBD5E1; font-size: 0.84rem; line-height: 1.55;">{row["Interpretación odds"]}<br><span style="color: #94A3B8;">{row["Interpretación probabilidad"]}</span></td>
        </tr>
        """

    return f"""
    <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(255,255,255,0.09); border-radius: 22px; overflow: hidden; box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1rem; margin-bottom: 1rem;">
        <div style="max-height: 620px; overflow-y: auto;">
            <table style="width: 100%; border-collapse: collapse;">
                <thead style="position: sticky; top: 0; background: rgba(15,23,42,0.98); z-index: 3;">
                    <tr>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Variable</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Valor</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">SHAP</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Factor</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Efecto</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Prob. inicial</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Prob. posterior</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Cambio</th>
                        <th style="padding: 0.95rem; text-align: left; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08rem;">Interpretación</th>
                    </tr>
                </thead>
                <tbody>
                    {filas}
                </tbody>
            </table>
        </div>
    </div>
    """


def calcular_shap_clasificacion(modelo, input_df):
    import shap

    modelo_base = modelo
    X_shap = input_df.copy()
    nombres_features = list(input_df.columns)

    if hasattr(modelo, "named_steps"):
        pasos = list(modelo.named_steps.items())
        modelo_base = pasos[-1][1]

        for _, paso in pasos[:-1]:
            X_shap = paso.transform(X_shap)

            if hasattr(paso, "get_feature_names_out"):
                try:
                    nombres_features = list(paso.get_feature_names_out(nombres_features))
                except Exception:
                    try:
                        nombres_features = list(paso.get_feature_names_out())
                    except Exception:
                        pass

    if hasattr(X_shap, "toarray"):
        X_shap = X_shap.toarray()

    explainer = shap.TreeExplainer(modelo_base)
    valores_shap = explainer.shap_values(X_shap)

    if isinstance(valores_shap, list):
        valores_shap = valores_shap[1] if len(valores_shap) > 1 else valores_shap[0]

    valores_shap = np.asarray(valores_shap)

    if valores_shap.ndim == 1:
        aportes = valores_shap
    else:
        aportes = valores_shap[0]

    base_value = explainer.expected_value

    if isinstance(base_value, (list, tuple, np.ndarray)):
        base_array = np.asarray(base_value).ravel()
        base_value = float(base_array[1] if base_array.shape[0] > 1 else base_array[0])
    else:
        base_value = float(base_value)

    cantidad = min(len(aportes), len(nombres_features))
    aportes = aportes[:cantidad]
    nombres_features = nombres_features[:cantidad]

    registros_detalle = []

    for i, nombre_transformado in enumerate(nombres_features):
        info_feature = extraer_info_feature_transformada_clasificacion(
            nombre_transformado,
            list(input_df.columns)
        )

        variable_original = info_feature["variable_original"]
        tipo_feature = info_feature["tipo"]
        categoria_feature = info_feature["categoria"]
        nombre_limpio = info_feature["nombre_limpio"]

        if variable_original in input_df.columns:
            valor_original = input_df.iloc[0][variable_original]
        else:
            valor_original = "Variable transformada"

        grupo_grafica = "otros"

        if tipo_feature == "onehot":
            categorias_posibles = normalizar_categoria_clasificacion(categoria_feature)
            valor_original_posible = normalizar_categoria_clasificacion(valor_original)
            esta_activa = len(categorias_posibles.intersection(valor_original_posible)) > 0

            valor_elegido = "1" if esta_activa else "0"

            nombre_base = MAPA_NOMBRES_CLASIFICACION.get(variable_original, variable_original)

            if variable_original == "SEX":
                categoria_mostrada = MAPA_SEX.get(int(float(categoria_feature)), str(categoria_feature))
            elif variable_original == "MARRIAGE":
                categoria_mostrada = MAPA_MARRIAGE.get(int(float(categoria_feature)), str(categoria_feature))
            else:
                categoria_mostrada = str(categoria_feature)

            variable_detalle = f"{nombre_base} = {categoria_mostrada}"
            valor_grafica = formatear_valor_clasificacion(variable_original, valor_original)

            if esta_activa and variable_original in FEATURES_CLASSIFICATION_APP_ORIG:
                grupo_grafica = variable_original

        elif tipo_feature == "original":
            valor_elegido = formatear_valor_clasificacion(variable_original, valor_original)
            categoria_mostrada = ""
            variable_detalle = MAPA_NOMBRES_CLASIFICACION.get(variable_original, variable_original)
            valor_grafica = valor_elegido

            if variable_original in FEATURES_CLASSIFICATION_APP_ORIG:
                grupo_grafica = variable_original

        else:
            valor_elegido = "Variable transformada"
            categoria_mostrada = ""
            variable_detalle = nombre_limpio
            valor_grafica = "Variable interna"
            grupo_grafica = "otros"

        registros_detalle.append(
            {
                "Variable técnica": nombre_limpio,
                "Variable original": variable_original,
                "Grupo gráfico": grupo_grafica,
                "Variable": variable_detalle,
                "Categoría": categoria_mostrada,
                "Valor elegido": valor_elegido,
                "Valor gráfico": valor_grafica,
                "Aporte al riesgo": float(aportes[i])
            }
        )

    df_detalle = pd.DataFrame(registros_detalle)

    df_detalle["Aporte absoluto"] = df_detalle["Aporte al riesgo"].abs()
    df_detalle["Dirección"] = np.where(
        df_detalle["Aporte al riesgo"] >= 0,
        "Aumenta riesgo",
        "Disminuye riesgo"
    )
    df_detalle["Aporte mostrado"] = df_detalle["Aporte al riesgo"].map(formatear_aporte_riesgo)
    df_detalle["Factor odds"] = df_detalle["Aporte al riesgo"].map(formatear_factor_odds)
    df_detalle["Interpretación odds"] = df_detalle["Aporte al riesgo"].map(interpretar_odds)

    orden_formulario = {
        variable: posicion
        for posicion, variable in enumerate(FEATURES_CLASSIFICATION_APP_ORIG + ["otros"])
    }

    df_detalle["Orden formulario"] = df_detalle["Variable original"].map(
        lambda x: orden_formulario.get(x, len(orden_formulario))
    )

    df_detalle = df_detalle.sort_values(
        ["Orden formulario", "Aporte absoluto"],
        ascending=[True, False]
    ).reset_index(drop=True)

    registros_grafica = []

    for variable in FEATURES_CLASSIFICATION_APP_ORIG:
        df_variable = df_detalle[df_detalle["Grupo gráfico"] == variable].copy()

        aporte_total = 0.0

        if not df_variable.empty:
            aporte_total = float(df_variable["Aporte al riesgo"].sum())

        registros_grafica.append(
            {
                "Variable técnica": variable,
                "Variable": MAPA_NOMBRES_CLASIFICACION.get(variable, variable),
                "Valor elegido": formatear_valor_clasificacion(variable, input_df.iloc[0][variable]),
                "Aporte al riesgo": aporte_total
            }
        )

    df_otros = df_detalle[df_detalle["Grupo gráfico"] == "otros"].copy()

    if not df_otros.empty:
        registros_grafica.append(
            {
                "Variable técnica": "otros",
                "Variable": "Otros factores del pipeline",
                "Valor elegido": f"{df_otros.shape[0]} variables agrupadas",
                "Aporte al riesgo": float(df_otros["Aporte al riesgo"].sum())
            }
        )

    df_grafica = pd.DataFrame(registros_grafica)

    df_grafica["Aporte absoluto"] = df_grafica["Aporte al riesgo"].abs()
    df_grafica["Dirección"] = np.where(
        df_grafica["Aporte al riesgo"] >= 0,
        "Aumenta riesgo",
        "Disminuye riesgo"
    )
    df_grafica["Aporte mostrado"] = df_grafica["Aporte al riesgo"].map(formatear_aporte_riesgo)
    df_grafica["Factor odds"] = df_grafica["Aporte al riesgo"].map(formatear_factor_odds)
    df_grafica["Interpretación odds"] = df_grafica["Aporte al riesgo"].map(interpretar_odds)
    df_grafica["Orden formulario"] = df_grafica["Variable técnica"].map(
        lambda x: orden_formulario.get(x, len(orden_formulario))
    )

    df_grafica = df_grafica.sort_values("Orden formulario").reset_index(drop=True)

    return base_value, df_grafica, df_detalle


def crear_grafica_cascada_shap_clasificacion(base_value, df_shap_grafica):
    import plotly.graph_objects as go

    df_plot = df_shap_grafica.copy()

    etiquetas = (
        df_plot["Variable"]
        + "<br><span style='font-size:11px;color:#94A3B8;'>"
        + df_plot["Valor elegido"].astype(str)
        + "</span>"
    ).tolist()

    medidas = ["absolute"] + ["relative"] * len(df_plot) + ["total"]
    x_valores = ["Riesgo base"] + etiquetas + ["Puntaje final"]
    y_valores = [base_value] + df_plot["Aporte al riesgo"].tolist() + [0]

    puntaje_final = base_value + float(df_plot["Aporte al riesgo"].sum())

    textos = (
        [f"{base_value:.4f}"]
        + df_plot["Aporte al riesgo"].map(formatear_aporte_riesgo).tolist()
        + [f"{puntaje_final:.4f}"]
    )

    hover_textos = (
        [f"Puntaje base del modelo: {base_value:.4f}"]
        + df_plot["Aporte al riesgo"].map(lambda x: f"Aporte SHAP: {formatear_aporte_riesgo(x)} log-odds<br>Factor odds: {formatear_factor_odds(x)}<br>{interpretar_odds(x)}").tolist()
        + [f"Puntaje final: {puntaje_final:.4f}"]
    )

    fig = go.Figure(
        go.Waterfall(
            name="SHAP",
            orientation="v",
            measure=medidas,
            x=x_valores,
            y=y_valores,
            text=textos,
            textposition="outside",
            customdata=hover_textos,
            connector={
                "line": {
                    "color": "rgba(148, 163, 184, 0.35)",
                    "width": 1
                }
            },
            increasing={
                "marker": {
                    "color": "rgba(247, 215, 116, 0.92)",
                    "line": {
                        "color": "rgba(247, 215, 116, 1)",
                        "width": 1
                    }
                }
            },
            decreasing={
                "marker": {
                    "color": "rgba(0, 255, 204, 0.86)",
                    "line": {
                        "color": "rgba(0, 255, 204, 1)",
                        "width": 1
                    }
                }
            },
            totals={
                "marker": {
                    "color": "rgba(59, 130, 246, 0.88)",
                    "line": {
                        "color": "rgba(59, 130, 246, 1)",
                        "width": 1
                    }
                }
            },
            hovertemplate=(
                "<b>%{x}</b><br>"
                "%{customdata}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=720,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.28)",
        font=dict(
            color="#F8FAFC",
            family="Inter, Arial"
        ),
        margin=dict(l=20, r=20, t=30, b=165),
        xaxis=dict(
            tickangle=-35,
            tickfont=dict(size=10, color="#CBD5E1")
        ),
        yaxis=dict(
            title="Aporte al puntaje interno de riesgo",
            tickformat=".3f",
            gridcolor="rgba(148,163,184,0.12)",
            zerolinecolor="rgba(248,250,252,0.25)"
        ),
        showlegend=False
    )

    return fig


def formulario_clasificacion():
    metadata_clf = cargar_metadata_clasificacion()
    rangos = metadata_clf["rangos"]
    opciones = metadata_clf["opciones"]

    total_clientes = metadata_clf["total_clientes"]
    clientes_default = metadata_clf["clientes_default"]
    pct_default = 100 * clientes_default / total_clientes

    render_html(
        f"""
        <div class="map-intro-card" style="margin-top: 0; border-color: rgba(247, 215, 116, 0.22);">
            <div class="map-intro-kicker" style="background: rgba(247, 215, 116, 0.10); border-color: rgba(247, 215, 116, 0.26); color: #F7D774;">
                Saul Goodman & Associates · Credit Risk Engine
            </div>
            <h2>Predicción de riesgo de default</h2>
            <p>Este módulo estima si un prospecto podría incumplir el pago de la próxima cuota de su tarjeta de crédito. El formulario usa la base completa procesada: <strong>PAY_0 fue renombrada como PAY_1</strong>, la educación se agrupó en cuatro categorías y el estado civil se normalizó en tres categorías.</p>
        </div>
        """
    )

    render_html(
        f"""
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.9rem; margin-bottom: 1.2rem;">
            <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Clientes</div>
                <div style="color: #F8FAFC; font-size: 1.65rem; font-weight: 900; line-height: 1.1;">{total_clientes:,}</div>
                <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">perfiles procesados</div>
            </div>
            <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Default</div>
                <div style="color: #F7D774; font-size: 1.65rem; font-weight: 900; line-height: 1.1;">{pct_default:.1f}%</div>
                <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">incumple cuota</div>
            </div>
            <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Variable clave</div>
                <div style="color: #F7D774; font-size: 1.35rem; font-weight: 900; line-height: 1.1;">PAY_1</div>
                <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">antes PAY_0</div>
            </div>
            <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(247,215,116,0.18); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.07rem; font-weight: 800; margin-bottom: 0.45rem;">Modelo</div>
                <div style="color: #00FFCC; font-size: 1.35rem; font-weight: 900; line-height: 1.1;">XGBoost</div>
                <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.35rem;">clasificador final</div>
            </div>
        </div>
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        LIMIT_BAL = st.number_input(
            "Límite de crédito (NT$)",
            min_value=rangos["LIMIT_BAL"]["min"],
            max_value=rangos["LIMIT_BAL"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "LIMIT_BAL", 200000),
            step=10000
        )

        SEX = st.selectbox(
            "Sexo",
            options=opciones["SEX"],
            format_func=lambda x: MAPA_SEX.get(x, str(x)),
            index=opciones["SEX"].index(2) if 2 in opciones["SEX"] else 0
        )

        EDUCATION = st.selectbox(
            "Educación",
            options=opciones["EDUCATION"],
            format_func=lambda x: MAPA_EDUCATION.get(x, str(x)),
            index=opciones["EDUCATION"].index(2) if 2 in opciones["EDUCATION"] else 0
        )

        MARRIAGE = st.selectbox(
            "Estado civil",
            options=opciones["MARRIAGE"],
            format_func=lambda x: MAPA_MARRIAGE.get(x, str(x)),
            index=opciones["MARRIAGE"].index(2) if 2 in opciones["MARRIAGE"] else 0
        )

        AGE = st.number_input(
            "Edad",
            min_value=rangos["AGE"]["min"],
            max_value=rangos["AGE"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "AGE", 35),
            step=1
        )

    with col2:
        st.markdown("#### Historial de pago")

        PAY_1 = st.selectbox(
            "PAY_1 - Septiembre",
            opciones["PAY_1"],
            format_func=lambda x: f"{x} · {MAPA_PAY_STATUS.get(x, str(x))}",
            index=opciones["PAY_1"].index(0) if 0 in opciones["PAY_1"] else 0
        )

        PAY_2 = st.selectbox(
            "PAY_2 - Agosto",
            opciones["PAY_2"],
            format_func=lambda x: f"{x} · {MAPA_PAY_STATUS.get(x, str(x))}",
            index=opciones["PAY_2"].index(0) if 0 in opciones["PAY_2"] else 0
        )

        PAY_3 = st.selectbox(
            "PAY_3 - Julio",
            opciones["PAY_3"],
            format_func=lambda x: f"{x} · {MAPA_PAY_STATUS.get(x, str(x))}",
            index=opciones["PAY_3"].index(0) if 0 in opciones["PAY_3"] else 0
        )

        PAY_4 = st.selectbox(
            "PAY_4 - Junio",
            opciones["PAY_4"],
            format_func=lambda x: f"{x} · {MAPA_PAY_STATUS.get(x, str(x))}",
            index=opciones["PAY_4"].index(0) if 0 in opciones["PAY_4"] else 0
        )

        PAY_5 = st.selectbox(
            "PAY_5 - Mayo",
            opciones["PAY_5"],
            format_func=lambda x: f"{x} · {MAPA_PAY_STATUS.get(x, str(x))}",
            index=opciones["PAY_5"].index(0) if 0 in opciones["PAY_5"] else 0
        )

        PAY_6 = st.selectbox(
            "PAY_6 - Abril",
            opciones["PAY_6"],
            format_func=lambda x: f"{x} · {MAPA_PAY_STATUS.get(x, str(x))}",
            index=opciones["PAY_6"].index(0) if 0 in opciones["PAY_6"] else 0
        )

    with col3:
        st.markdown("#### Estados de cuenta")

        BILL_AMT1 = st.number_input(
            "BILL_AMT1 - Septiembre",
            min_value=rangos["BILL_AMT1"]["min"],
            max_value=rangos["BILL_AMT1"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "BILL_AMT1", 50000),
            step=1000
        )

        BILL_AMT2 = st.number_input(
            "BILL_AMT2 - Agosto",
            min_value=rangos["BILL_AMT2"]["min"],
            max_value=rangos["BILL_AMT2"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "BILL_AMT2", 48000),
            step=1000
        )

        BILL_AMT3 = st.number_input(
            "BILL_AMT3 - Julio",
            min_value=rangos["BILL_AMT3"]["min"],
            max_value=rangos["BILL_AMT3"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "BILL_AMT3", 46000),
            step=1000
        )

        BILL_AMT4 = st.number_input(
            "BILL_AMT4 - Junio",
            min_value=rangos["BILL_AMT4"]["min"],
            max_value=rangos["BILL_AMT4"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "BILL_AMT4", 43000),
            step=1000
        )

        BILL_AMT5 = st.number_input(
            "BILL_AMT5 - Mayo",
            min_value=rangos["BILL_AMT5"]["min"],
            max_value=rangos["BILL_AMT5"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "BILL_AMT5", 40000),
            step=1000
        )

        BILL_AMT6 = st.number_input(
            "BILL_AMT6 - Abril",
            min_value=rangos["BILL_AMT6"]["min"],
            max_value=rangos["BILL_AMT6"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "BILL_AMT6", 38000),
            step=1000
        )

    st.markdown("### Pagos realizados")

    col4, col5, col6 = st.columns(3)

    with col4:
        PAY_AMT1 = st.number_input(
            "PAY_AMT1 - Septiembre",
            min_value=rangos["PAY_AMT1"]["min"],
            max_value=rangos["PAY_AMT1"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "PAY_AMT1", 5000),
            step=500
        )

        PAY_AMT2 = st.number_input(
            "PAY_AMT2 - Agosto",
            min_value=rangos["PAY_AMT2"]["min"],
            max_value=rangos["PAY_AMT2"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "PAY_AMT2", 5000),
            step=500
        )

    with col5:
        PAY_AMT3 = st.number_input(
            "PAY_AMT3 - Julio",
            min_value=rangos["PAY_AMT3"]["min"],
            max_value=rangos["PAY_AMT3"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "PAY_AMT3", 5000),
            step=500
        )

        PAY_AMT4 = st.number_input(
            "PAY_AMT4 - Junio",
            min_value=rangos["PAY_AMT4"]["min"],
            max_value=rangos["PAY_AMT4"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "PAY_AMT4", 5000),
            step=500
        )

    with col6:
        PAY_AMT5 = st.number_input(
            "PAY_AMT5 - Mayo",
            min_value=rangos["PAY_AMT5"]["min"],
            max_value=rangos["PAY_AMT5"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "PAY_AMT5", 5000),
            step=500
        )

        PAY_AMT6 = st.number_input(
            "PAY_AMT6 - Abril",
            min_value=rangos["PAY_AMT6"]["min"],
            max_value=rangos["PAY_AMT6"]["max"],
            value=valor_en_rango_clasificacion(metadata_clf, "PAY_AMT6", 5000),
            step=500
        )

    submitted = st.button("Predecir riesgo")

    if submitted:
        datos = {
            "LIMIT_BAL": LIMIT_BAL,
            "SEX": SEX,
            "EDUCATION": EDUCATION,
            "MARRIAGE": MARRIAGE,
            "AGE": AGE,
            "PAY_1": PAY_1,
            "PAY_2": PAY_2,
            "PAY_3": PAY_3,
            "PAY_4": PAY_4,
            "PAY_5": PAY_5,
            "PAY_6": PAY_6,
            "BILL_AMT1": BILL_AMT1,
            "BILL_AMT2": BILL_AMT2,
            "BILL_AMT3": BILL_AMT3,
            "BILL_AMT4": BILL_AMT4,
            "BILL_AMT5": BILL_AMT5,
            "BILL_AMT6": BILL_AMT6,
            "PAY_AMT1": PAY_AMT1,
            "PAY_AMT2": PAY_AMT2,
            "PAY_AMT3": PAY_AMT3,
            "PAY_AMT4": PAY_AMT4,
            "PAY_AMT5": PAY_AMT5,
            "PAY_AMT6": PAY_AMT6
        }

        input_df = pd.DataFrame([datos])
        input_df = input_df[FEATURES_CLASSIFICATION_APP_ORIG]

        clase_predicha = int(modelo_clasificacion.predict(input_df)[0])

        if hasattr(modelo_clasificacion, "predict_proba"):
            prob_default = float(modelo_clasificacion.predict_proba(input_df)[0][1])
        else:
            prob_default = np.nan

        prob_pct = prob_default * 100 if not np.isnan(prob_default) else np.nan

        if np.isnan(prob_default):
            color_riesgo = "#94A3B8"
            etiqueta = "Riesgo no disponible"
            decision = "No fue posible calcular la probabilidad de default."
            ancho_barra = 0

        elif prob_default >= 0.65:
            color_riesgo = "#F97316"
            etiqueta = "Riesgo alto"
            decision = "El caso debe revisarse antes de avanzar hacia una evaluación de crédito de vivienda."
            ancho_barra = prob_pct

        elif prob_default >= 0.35:
            color_riesgo = "#F7D774"
            etiqueta = "Riesgo intermedio"
            decision = "El caso puede continuar, pero conviene revisar capacidad de pago e historial reciente."
            ancho_barra = prob_pct

        else:
            color_riesgo = "#00FFCC"
            etiqueta = "Riesgo bajo"
            decision = "El perfil muestra una señal favorable para avanzar a revisión crediticia."
            ancho_barra = prob_pct

        clase_texto = "Default probable" if clase_predicha == 1 else "Pago probable"

        render_html(
            f"""
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(247,215,116,0.10), rgba(15,23,42,0.88)); border: 1px solid rgba(247,215,116,0.24); border-left: 6px solid {color_riesgo}; box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.25rem; margin-bottom: 1rem;">
                <div style="color: {color_riesgo}; font-size: 0.84rem; font-weight: 900; text-transform: uppercase; letter-spacing: 0.08rem; margin-bottom: 0.45rem;">
                    Predicción generada correctamente
                </div>
                <div style="font-size: 2rem; font-weight: 900; color: #F8FAFC; letter-spacing: -0.045rem; line-height: 1.1;">
                    {etiqueta} · {clase_texto}
                </div>
                <p style="color: #94A3B8; margin-top: 0.65rem; margin-bottom: 0.85rem; line-height: 1.6;">
                    {decision}
                </p>
                <div style="height: 14px; width: 100%; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; border: 1px solid rgba(255,255,255,0.08);">
                    <div style="height: 100%; width: {ancho_barra:.2f}%; background: linear-gradient(90deg, #00FFCC, #F7D774, #F97316); border-radius: 999px;"></div>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 0.45rem; color: #94A3B8; font-size: 0.82rem;">
                    <span>0%</span>
                    <span style="color: {color_riesgo}; font-weight: 900;">Probabilidad de default: {prob_pct:.2f}%</span>
                    <span>100%</span>
                </div>
            </div>
            """
        )

        # ----------------------------------------------------------------------
        # Interpretabilidad local con SHAP
        # ----------------------------------------------------------------------

        render_html(
            """
            <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(17, 25, 40, 0.86), rgba(15, 23, 42, 0.74)); border: 1px solid rgba(255,255,255,0.09); box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.35rem; margin-bottom: 1rem;">
                <div style="display: inline-flex; padding: 0.32rem 0.76rem; border-radius: 999px; background: rgba(247, 215, 116, 0.10); border: 1px solid rgba(247, 215, 116, 0.26); color: #F7D774; font-size: 0.84rem; font-weight: 800; margin-bottom: 0.70rem;">
                    Explicación local con SHAP
                </div>
                <h2 style="margin: 0; color: #F8FAFC; font-size: 1.52rem; font-weight: 900; letter-spacing: -0.045rem;">
                    ¿Qué factores aumentan o reducen el riesgo?
                </h2>
                <p style="margin-top: 0.62rem; margin-bottom: 0; color: #94A3B8; font-size: 0.98rem; line-height: 1.68; max-width: 960px;">
                    SHAP explica la predicción local sobre la escala interna del modelo, es decir, sobre <strong>log-odds</strong>. Un aporte positivo aumenta las odds de default; un aporte negativo las reduce. Para hacerlo interpretable, también se muestra el factor exponencial <strong>exp(SHAP)</strong>: si es mayor que 1 aumenta las odds, si es menor que 1 las reduce. La gráfica resume las variables del formulario y agrupa las columnas internas no activas del pipeline en <strong>Otros factores del pipeline</strong>.
                </p>
            </div>
            """
        )

        try:
            with st.spinner("Calculando explicación SHAP de la predicción..."):
                base_value, df_shap_grafica, df_shap_detalle = calcular_shap_clasificacion(
                    modelo_clasificacion,
                    input_df
                )

            df_shap_grafica = agregar_probabilidades_secuenciales_shap(
                df_shap_grafica,
                base_value
            )

            aporte_neto = float(df_shap_grafica["Aporte al riesgo"].sum())
            puntaje_final = base_value + aporte_neto
            prob_base_shap = log_odds_a_probabilidad(base_value)
            prob_final_shap = log_odds_a_probabilidad(puntaje_final)

            col_base, col_efecto, col_final = st.columns(3)

            with col_base:
                st.metric(
                    "Probabilidad base",
                    f"{100 * prob_base_shap:.2f}%",
                    help=f"Valor base SHAP en log-odds: {base_value:.4f}"
                )

            with col_efecto:
                st.metric(
                    "Efecto neto en log-odds",
                    formatear_aporte_riesgo(aporte_neto),
                    help="Suma de todos los aportes SHAP del perfil."
                )

            with col_final:
                st.metric(
                    "Probabilidad final explicada",
                    f"{100 * prob_final_shap:.2f}%",
                    help=f"Puntaje final SHAP en log-odds: {puntaje_final:.4f}"
                )

            top_shap = df_shap_grafica.sort_values("Aporte absoluto", ascending=False).head(6).copy()

            tarjetas_shap = ""

            for _, row in top_shap.iterrows():
                color_aporte = "#F7D774" if row["Aporte al riesgo"] >= 0 else "#00FFCC"
                texto_direccion = "Aumenta" if row["Aporte al riesgo"] >= 0 else "Disminuye"

                tarjetas_shap += f"""
                <div style="background: rgba(17,25,40,0.78); border: 1px solid rgba(255,255,255,0.09); border-radius: 18px; padding: 1rem; box-shadow: 0 12px 34px rgba(0,0,0,0.18);">
                    <div style="display: flex; justify-content: space-between; gap: 0.7rem; align-items: flex-start;">
                        <div>
                            <div style="color: #F8FAFC; font-weight: 900; font-size: 0.95rem;">{row["Variable"]}</div>
                            <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 0.2rem;">{row["Valor elegido"]}</div>
                        </div>
                        <div style="color: {color_aporte}; font-weight: 900; font-size: 0.95rem; white-space: nowrap;">{row["Aporte mostrado"]}</div>
                    </div>
                    <div style="margin-top: 0.75rem; color: {color_aporte}; font-size: 0.78rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.07rem;">
                        {texto_direccion} riesgo
                    </div>
                </div>
                """

            render_html(
                f"""
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(245px, 1fr)); gap: 0.95rem; margin-top: 1.1rem; margin-bottom: 1.25rem;">
                    {tarjetas_shap}
                </div>
                """
            )

            fig_shap = crear_grafica_cascada_shap_clasificacion(
                base_value,
                df_shap_grafica
            )

            st.plotly_chart(
                fig_shap,
                use_container_width=True,
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"]
                }
            )

            render_html(
                """
                <div style="padding: 1.35rem 1.45rem; border-radius: 24px; background: linear-gradient(145deg, rgba(247,215,116,0.08), rgba(15,23,42,0.84)); border: 1px solid rgba(247,215,116,0.22); box-shadow: 0 12px 34px rgba(0,0,0,0.24); margin-top: 1.35rem; margin-bottom: 1rem;">
                    <div style="display: inline-flex; padding: 0.32rem 0.76rem; border-radius: 999px; background: rgba(247,215,116,0.10); border: 1px solid rgba(247,215,116,0.26); color: #F7D774; font-size: 0.84rem; font-weight: 800; margin-bottom: 0.70rem;">
                        SHAP a odds
                    </div>
                    <h2 style="margin: 0; color: #F8FAFC; font-size: 1.52rem; font-weight: 900; letter-spacing: -0.045rem;">
                        Interpretación de cada aporte en odds de default
                    </h2>
                    <p style="margin-top: 0.62rem; margin-bottom: 0; color: #94A3B8; font-size: 0.98rem; line-height: 1.68; max-width: 980px;">
                        La columna SHAP está en log-odds. Para traducirla, se calcula exp(SHAP). Además, cada fila muestra la probabilidad de default desde la cual arranca ese aporte, la probabilidad posterior y el cambio en puntos porcentuales. Por ejemplo, un factor ×1.422 multiplica las odds de default por 1.422; el impacto exacto en probabilidad depende de la probabilidad inicial de esa fila.
                    </p>
                </div>
                """
            )

            render_html(
                construir_tabla_html_odds(df_shap_grafica)
            )

            df_shap_detalle_tabla = df_shap_detalle[
                [
                    "Variable técnica",
                    "Variable original",
                    "Variable",
                    "Valor elegido",
                    "Dirección",
                    "Aporte mostrado",
                    "Factor odds",
                    "Interpretación odds"
                ]
            ].rename(
                columns={
                    "Aporte mostrado": "Aporte SHAP",
                    "Factor odds": "exp(SHAP)"
                }
            )

            with st.expander("Ver detalle completo de todas las variables transformadas"):
                st.dataframe(
                    df_shap_detalle_tabla,
                    use_container_width=True,
                    hide_index=True
                )

        except ModuleNotFoundError:
            st.warning(
                "Para activar la explicación SHAP instala la librería con: pip install shap"
            )

        except Exception as e:
            st.info(
                "La predicción fue generada correctamente, pero no fue posible calcular la explicación SHAP para este modelo."
            )
            st.caption(str(e))

        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True
            )



# ==============================================================================
# 10. EJECUCIÓN SEGÚN LA PÁGINA SELECCIONADA
# ==============================================================================

if pagina == "Inicio":
    pagina_inicio()
elif pagina == "Predicción de viviendas":
    formulario_regresion()
else:
    formulario_clasificacion()
