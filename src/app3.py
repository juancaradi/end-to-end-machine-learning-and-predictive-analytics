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
    page_title="Dunphy Real Estate | Tech Division",
    page_icon="🏡",
    layout="wide"
)


# ==============================================================================
# 1.1 FUNCIÓN SEGURA PARA RENDERIZAR HTML
# ==============================================================================

def render_html(html: str):
    """
    Renderiza HTML evitando que Streamlit lo interprete como bloque de código.
    """
    cleaned_html = " ".join(line.strip() for line in html.strip().splitlines())
    st.markdown(cleaned_html, unsafe_allow_html=True)


# ==============================================================================
# 1.2 ESTILOS PERSONALIZADOS (MODERN ASTRO-LIKE UI)
# ==============================================================================

def aplicar_estilos():
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');

        :root {
            --bg-base: #0B0F19;
            --bg-surface: rgba(17, 25, 40, 0.75);
            --text-primary: #F8FAFC;
            --text-muted: #94A3B8;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --accent-cyan: #00FFCC;
            --accent-blue: #3B82F6;
            --glow-cyan: rgba(0, 255, 204, 0.15);
            --shadow-glass: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        }

        /* Tipografía y Fondo Global */
        .stApp {
            font-family: 'Inter', sans-serif;
            color: var(--text-primary);
            background-color: var(--bg-base);
            background-image: 
                radial-gradient(circle at 15% 50%, var(--glow-cyan), transparent 25%),
                radial-gradient(circle at 85% 30%, rgba(59, 130, 246, 0.1), transparent 25%);
            background-attachment: fixed;
        }

        /* Ocultar elementos por defecto de Streamlit */
        header[data-testid="stHeader"] { background: transparent; }
        footer { display: none; }

        /* Estilos del Sidebar */
        section[data-testid="stSidebar"] {
            background-color: rgba(11, 15, 25, 0.95) !important;
            border-right: 1px solid var(--border-subtle);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
        }

        section[data-testid="stSidebar"] * {
            color: var(--text-primary) !important;
        }

        /* Hero Section - Estilo Startup Moderno */
        .hero {
            position: relative;
            padding: 4rem 3rem;
            border-radius: 24px;
            background: linear-gradient(145deg, var(--bg-surface) 0%, rgba(11, 15, 25, 0.4) 100%);
            border: 1px solid var(--border-subtle);
            box-shadow: var(--shadow-glass);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            overflow: hidden;
            margin-bottom: 2rem;
        }

        .brand-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.4rem 1rem;
            border-radius: 9999px;
            background: rgba(0, 255, 204, 0.1);
            border: 1px solid rgba(0, 255, 204, 0.2);
            color: var(--accent-cyan);
            font-size: 0.85rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 1.5rem;
        }

        .hero h1 {
            font-size: clamp(2.5rem, 5vw, 4rem);
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 1.5rem;
            letter-spacing: -0.03em;
            color: var(--text-primary);
        }

        .gradient-text {
            background: linear-gradient(to right, var(--accent-cyan), var(--accent-blue));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        .hero p {
            font-size: 1.1rem;
            color: var(--text-muted);
            line-height: 1.7;
            max-width: 800px;
            margin-bottom: 1rem;
        }

        /* Tarjetas de Información (Glassmorphism) */
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 1.5rem;
            margin-bottom: 3rem;
        }

        .info-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 20px;
            padding: 2rem;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            transition: all 0.3s ease;
        }

        .info-card:hover {
            transform: translateY(-5px);
            border-color: rgba(0, 255, 204, 0.4);
            box-shadow: 0 10px 40px -10px var(--glow-cyan);
        }

        .info-card h3 {
            color: var(--accent-cyan);
            font-size: 1.25rem;
            font-weight: 600;
            margin-top: 0;
            margin-bottom: 1rem;
        }

        .info-card p {
            color: var(--text-muted);
            font-size: 0.95rem;
            line-height: 1.6;
            margin: 0;
        }

        /* Tarjeta del Open House */
        .open-house-card {
            display: flex;
            align-items: center;
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.9));
            border: 1px solid var(--border-subtle);
            border-radius: 20px;
            padding: 2rem;
            margin: 2rem 0;
            gap: 2rem;
        }

        .calendar-tile {
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 1rem;
            text-align: center;
            min-width: 120px;
        }

        .calendar-month { color: var(--accent-cyan); font-weight: 600; text-transform: uppercase; font-size: 0.9rem;}
        .calendar-day { font-size: 2.5rem; font-weight: 800; color: #FFF; line-height: 1.2; }
        .calendar-caption { color: var(--text-muted); font-size: 0.8rem; }

        .open-house-content h3 {
            font-size: 1.5rem;
            margin: 0 0 0.5rem 0;
            color: #FFF;
        }

        .open-house-content p {
            color: var(--text-muted);
            margin: 0 0 1rem 0;
        }

        .event-meta span {
            display: inline-block;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 0.4rem 0.8rem;
            border-radius: 8px;
            font-size: 0.85rem;
            margin-right: 0.5rem;
            color: #E2E8F0;
        }

        /* Estilos de Botones y Formularios de Streamlit */
        .stButton > button {
            background: linear-gradient(to right, var(--accent-cyan), var(--accent-blue));
            color: #000 !important;
            font-weight: 600;
            border: none;
            border-radius: 12px;
            padding: 0.5rem 2rem;
            transition: opacity 0.2s;
        }
        .stButton > button:hover { opacity: 0.9; }

        div[data-testid="stForm"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 20px;
            padding: 2rem;
            backdrop-filter: blur(16px);
        }

        /* Ajustes responsivos */
        @media (max-width: 768px) {
            .open-house-card { flex-direction: column; text-align: center; }
            .hero { padding: 2rem 1.5rem; }
            .hero h1 { font-size: 2rem; }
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

    # Siguiente sábado.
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
        "date", "price", "bedrooms", "bathrooms", "sqft_living",
        "grade", "zipcode", "lat", "long"
    ]

    df = df[columnas].dropna(subset=["price", "lat", "long"]).copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["Fecha de venta"] = df["date"].dt.strftime("%d/%m/%Y").fillna("No disponible")

    df["Precio"] = df["price"].map(lambda x: f"${x:,.0f}")
    df["Habitaciones"] = df["bedrooms"]
    df["Baños"] = df["bathrooms"]
    df["Área habitable"] = df["sqft_living"]
    df["Calidad"] = df["grade"]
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
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above",
    "sqft_basement", "yr_built", "zipcode", "lat", "long",
    "sqft_living15", "sqft_lot15", "sale_year", "sale_month",
    "is_renovated", "years_since_renovation"
]

FEATURES_CLASSIFICATION_ORIG = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
    "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2",
    "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

if any("__" in str(col) for col in features_regression):
    features_regression = FEATURES_REGRESSION_ORIG

if any("__" in str(col) for col in features_classification):
    features_classification = FEATURES_CLASSIFICATION_ORIG

features_regression = list(features_regression)
features_classification = list(features_classification)


# ==============================================================================
# 6. BARRA LATERAL DE NAVEGACIÓN (SAAS MODERN UI)
# ==============================================================================

with st.sidebar:
    # Logo o branding superior
    st.markdown(
        """
        <h2 style="color: #F8FAFC; margin-bottom: 0; font-weight: 800; letter-spacing: -1px;">
            Dunphy <span style="color: #00FFCC;">Real Estate</span>
        </h2>
        <p style="color: #94A3B8; font-size: 0.85rem; margin-top: -5px; margin-bottom: 25px;">
            AI Analytics Platform
        </p>
        """, 
        unsafe_allow_html=True
    )

    # Menú de opciones estilizado
    pagina = option_menu(
        menu_title=None,  # Ocultamos el título por defecto
        options=["Inicio", "Predicción de viviendas", "Predicción de default"],
        icons=["house-door", "building", "credit-card"],  # Íconos de Bootstrap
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

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    # Tarjeta de Perfil de Usuario (Estilo Dashboard)
    st.markdown(
        """
        <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 15px; display: flex; align-items: center; gap: 15px; backdrop-filter: blur(10px);">
            <div style="width: 42px; height: 42px; border-radius: 50%; background: linear-gradient(135deg, #00FFCC, #3B82F6); display: flex; align-items: center; justify-content: center; font-weight: 800; color: #0B0F19; font-size: 1.1rem;">
                PD
            </div>
            <div>
                <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; line-height: 1.2;">Phil Dunphy</div>
                <div style="font-size: 0.8rem; color: #94A3B8;">Senior Realtor</div>
            </div>
        </div>
        """, 
        unsafe_allow_html=True
    )

    # Estado del sistema
    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 20px 0;'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-size: 0.8rem; color: #94A3B8;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                <span>🟢 Modelos Core</span>
                <span style="color: #00FFCC;">Online</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span>⚡ XGBoost Engine</span>
                <span style="color: #00FFCC;">v2.0.3</span>
            </div>
        </div>
        """, 
        unsafe_allow_html=True
    )


# ==============================================================================
# 7. PÁGINA DE INICIO (DUAL: REAL ESTATE & CREDIT RISK)
# ==============================================================================

def pagina_inicio():
    # Creamos dos pestañas para separar los universos
    tab_real_estate, tab_credit_risk = st.tabs(["🏠 Dunphy Real Estate", "⚖️ Saul Goodman & Associates"])

    # --------------------------------------------------------------------------
    # PESTAÑA 1: DUNPHY REAL ESTATE (REGRESIÓN)
    # --------------------------------------------------------------------------
    with tab_real_estate:
        df_mapa, df_ultimas = cargar_datos_regresion_intro()
        open_house = obtener_proximo_open_house()

        render_html(
            """
            <div class="hero">
                <div class="brand-pill">Dunphy Real Estate · Tech Division</div>
                <h1>Bienvenido a la inmobiliaria donde los <span class="gradient-text">datos también opinan</span></h1>
                <p>Desde nuestra oficina en Seattle, ayudamos a compradores curiosos, vendedores indecisos y agentes con exceso de café a estimar precios de vivienda usando Machine Learning.</p>
                <p>Nuestro modelo evalúa el mercado de King County procesando variables estructurales y espaciales para entregar una tasación clara. Creemos que una buena casa necesita luz natural, buena ubicación y un modelo predictivo que no entre en pánico durante el open house.</p>
            </div>
            """
        )

        render_html(
            """
            <div class="info-grid">
                <div class="info-card">
                    <h3>¿Qué hace el modelo?</h3>
                    <p>Estima el precio de venta de una vivienda a partir de sus características físicas, geográficas y de calidad. No reemplaza al agente, pero le da una segunda opinión con menos corbata y más datos.</p>
                </div>
                <div class="info-card">
                    <h3>¿Dónde ocurre?</h3>
                    <p>El algoritmo opera sobre ventas reales en King County, Washington, un sector donde la plusvalía es estricta. Como diría Phil: Seattle no perdona una mala latitud.</p>
                </div>
                <div class="info-card">
                    <h3>¿Cómo se usa?</h3>
                    <p>Explora el mapa interactivo debajo y luego entra al módulo predictivo en la barra lateral para simular un inmueble propio.</p>
                </div>
            </div>
            """
        )

        st.markdown("### Mapa de Valor Inmobiliario Reciente")
        
        fig = px.scatter_mapbox(
            df_mapa, lat="lat", lon="long", color="price",
            size="sqft_living", size_max=12, zoom=8.8, height=500,
            hover_name="Precio", hover_data={"price": False, "lat": False, "long": False, "sqft_living": False},
            color_continuous_scale="Tealgrn"
        )
        fig.update_layout(
            mapbox_style="carto-darkmatter", margin={"r": 0, "t": 0, "l": 0, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#F8FAFC")
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------------------------------
    # PESTAÑA 2: SAUL GOODMAN (CLASIFICACIÓN / RIESGO)
    # --------------------------------------------------------------------------
    with tab_credit_risk:
        render_html(
            """
            <div class="hero" style="background: linear-gradient(145deg, rgba(30, 25, 10, 0.86) 0%, rgba(11, 15, 25, 0.95) 100%); border-color: rgba(247, 215, 116, 0.2);">
                <div class="brand-pill" style="color: #F7D774; border-color: #F7D774; background: rgba(247, 215, 116, 0.1);">
                    Saul Goodman & Associates · Risk Management
                </div>
                <h1>Sabemos si van a pagar, antes de que <span style="background: linear-gradient(135deg, #F7D774, #D9ED92); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">ellos mismos lo sepan.</span></h1>
                <p>En el mundo de los créditos, la esperanza no es una estrategia. Hemos desarrollado un motor de Machine Learning que analiza el comportamiento financiero para predecir quién entrará en default el próximo mes.</p>
                <p>Analizamos historiales de pago, límites de crédito aprobados y facturación reciente. Porque un cliente solvente es buen negocio para el banco, pero predecir un default a tiempo... bueno, para eso nos llamas a nosotros.</p>
                <div class="hero-stats">
                    <div class="hero-stat" style="border-color: rgba(247, 215, 116, 0.3);"><strong>30,000</strong><span>Perfiles analizados</span></div>
                    <div class="hero-stat" style="border-color: rgba(247, 215, 116, 0.3);"><strong>XGBoost</strong><span>Motor predictivo base</span></div>
                    <div class="hero-stat" style="border-color: rgba(247, 215, 116, 0.3);"><strong>Probabilidad</strong><span>Detección de moratoria</span></div>
                </div>
            </div>
            """
        )

        render_html(
            """
            <div class="info-grid">
                <div class="info-card" style="border-top: 3px solid #F7D774;">
                    <h3 style="color: #F7D774;">¿Qué hace el algoritmo?</h3>
                    <p>Evalúa el riesgo crediticio mediante un modelo de clasificación binaria. A partir de variables transaccionales de los últimos seis meses, predice matemáticamente la probabilidad de que la tarjeta de crédito pase a estado de mora (Default).</p>
                </div>
                <div class="info-card" style="border-top: 3px solid #F7D774;">
                    <h3 style="color: #F7D774;">El poder del historial</h3>
                    <p>No nos importa tanto la edad o el estado civil; el modelo ha descubierto que el estado de pago del mes inmediatamente anterior (PAY_1) es el indicador supremo. Como diría Jimmy: el pasado reciente es el mejor profeta del futuro.</p>
                </div>
                <div class="info-card" style="border-top: 3px solid #F7D774;">
                    <h3 style="color: #F7D774;">¿Cómo se usa?</h3>
                    <p>Ve a la sección "Predicción de default" en el menú. Ingresa los datos del prospecto y deja que el ensamble de árboles dictamine si debes aprobar el crédito o prepararte para enviar las notificaciones de cobro.</p>
                </div>
            </div>
            """
        )

        # Un pequeño bloque visual simulando un disclaimer legal
        render_html(
            """
            <div style="background: rgba(247, 215, 116, 0.05); border-left: 4px solid #F7D774; padding: 15px; border-radius: 8px; margin-top: 20px;">
                <span style="color: #F7D774; font-size: 0.85rem; font-weight: 700; text-transform: uppercase;">Aviso Legal de Saul Goodman & Associates:</span>
                <p style="color: #94A3B8; font-size: 0.8rem; margin-top: 5px; margin-bottom: 0;">Las predicciones de este modelo XGBoost tienen fines puramente analíticos. Saul Goodman & Associates no se hace responsable si el comité de crédito ignora una alerta de riesgo y el cliente desaparece en una minivan rumbo a Nebraska. Better Call Saul.</p>
            </div>
            """
        )


# ==============================================================================
# 8. FORMULARIO DE REGRESIÓN
# ==============================================================================

def formulario_regresion():
    st.header("Predicción de precio de vivienda")
    st.markdown(
        """
        Simula una propiedad para estimar su precio de venta. Ajusta las características
        como si estuvieras construyendo la ficha inmobiliaria de un cliente.
        """
    )

    with st.form("form_regresion"):
        col1, col2, col3 = st.columns(3)

        with col1:
            bedrooms = st.number_input("Habitaciones", min_value=0, max_value=20, value=3, step=1)
            bathrooms = st.number_input("Baños", min_value=0.0, max_value=10.0, value=2.0, step=0.25)
            sqft_living = st.number_input("Área habitable (sqft)", min_value=100, max_value=15000, value=2000, step=50)
            sqft_lot = st.number_input("Área del lote (sqft)", min_value=500, max_value=2000000, value=7500, step=100)
            floors = st.selectbox("Pisos", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=0)
            waterfront = st.selectbox("Frente al agua", ["No", "Sí"])

        with col2:
            view = st.slider("Calidad de la vista", min_value=0, max_value=4, value=0)
            condition = st.slider("Condición general", min_value=1, max_value=5, value=3)
            grade = st.slider("Calidad de construcción (grade)", min_value=1, max_value=13, value=7)
            sqft_above = st.number_input("Área sobre nivel del suelo (sqft)", min_value=0, max_value=15000, value=1800, step=50)
            sqft_basement = st.number_input("Área de sótano (sqft)", min_value=0, max_value=5000, value=0, step=50)
            yr_built = st.number_input("Año de construcción", min_value=1900, max_value=2026, value=1980, step=1)

        with col3:
            zipcode = st.number_input("Código postal", min_value=98000, max_value=98200, value=98103, step=1)
            lat = st.number_input("Latitud", min_value=47.0, max_value=48.0, value=47.60, step=0.0001, format="%.4f")
            long = st.number_input("Longitud", min_value=-123.0, max_value=-121.0, value=-122.30, step=0.0001, format="%.4f")
            sqft_living15 = st.number_input("Área habitable vecindario (sqft_living15)", min_value=100, max_value=10000, value=1900, step=50)
            sqft_lot15 = st.number_input("Área lote vecindario (sqft_lot15)", min_value=500, max_value=1000000, value=7500, step=100)
            sale_year = st.selectbox("Año de venta", [2014, 2015], index=0)
            sale_month = st.slider("Mes de venta", min_value=1, max_value=12, value=6)

        st.markdown("### Información de renovación")

        col4, col5 = st.columns(2)

        with col4:
            renovada = st.selectbox("¿La vivienda fue renovada?", ["No", "Sí"])

        with col5:
            if renovada == "Sí":
                yr_renovated = st.number_input(
                    "Año de renovación",
                    min_value=1900,
                    max_value=2026,
                    value=2005,
                    step=1
                )
            else:
                yr_renovated = 0

        submitted = st.form_submit_button("Predecir precio")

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

        st.success("Predicción generada correctamente.")
        st.metric(
            label="Precio estimado de la vivienda",
            value=f"${prediccion:,.0f}"
        )

        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(input_df, use_container_width=True)


# ==============================================================================
# 9. FORMULARIO DE CLASIFICACIÓN
# ==============================================================================

def formulario_clasificacion():
    st.header("Predicción de riesgo de default")
    st.markdown(
        """
        Ingrese el perfil financiero del cliente para estimar si puede incurrir en
        incumplimiento de pago de tarjeta de crédito.
        """
    )

    with st.form("form_clasificacion"):
        col1, col2, col3 = st.columns(3)

        with col1:
            LIMIT_BAL = st.number_input("Límite de crédito", min_value=0, max_value=1000000, value=200000, step=10000)
            SEX = st.selectbox("Sexo", options=[1, 2], format_func=lambda x: "Hombre" if x == 1 else "Mujer")
            EDUCATION = st.selectbox(
                "Educación",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Posgrado",
                    2: "Universidad",
                    3: "Bachillerato",
                    4: "Otros"
                }[x]
            )
            MARRIAGE = st.selectbox(
                "Estado civil",
                options=[1, 2, 3],
                format_func=lambda x: {
                    1: "Casado",
                    2: "Soltero",
                    3: "Otros"
                }[x]
            )
            AGE = st.number_input("Edad", min_value=18, max_value=100, value=35, step=1)

        with col2:
            st.markdown("**Historial de pago**")
            opciones_pay = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

            PAY_1 = st.selectbox("PAY_1 - Septiembre", opciones_pay, index=2)
            PAY_2 = st.selectbox("PAY_2 - Agosto", opciones_pay, index=2)
            PAY_3 = st.selectbox("PAY_3 - Julio", opciones_pay, index=2)
            PAY_4 = st.selectbox("PAY_4 - Junio", opciones_pay, index=2)
            PAY_5 = st.selectbox("PAY_5 - Mayo", opciones_pay, index=2)
            PAY_6 = st.selectbox("PAY_6 - Abril", opciones_pay, index=2)

        with col3:
            st.markdown("**Estados de cuenta**")
            BILL_AMT1 = st.number_input("BILL_AMT1", value=50000, step=1000)
            BILL_AMT2 = st.number_input("BILL_AMT2", value=48000, step=1000)
            BILL_AMT3 = st.number_input("BILL_AMT3", value=46000, step=1000)
            BILL_AMT4 = st.number_input("BILL_AMT4", value=43000, step=1000)
            BILL_AMT5 = st.number_input("BILL_AMT5", value=40000, step=1000)
            BILL_AMT6 = st.number_input("BILL_AMT6", value=38000, step=1000)

        st.markdown("### Pagos realizados")

        col4, col5, col6 = st.columns(3)

        with col4:
            PAY_AMT1 = st.number_input("PAY_AMT1", min_value=0, value=5000, step=500)
            PAY_AMT2 = st.number_input("PAY_AMT2", min_value=0, value=5000, step=500)

        with col5:
            PAY_AMT3 = st.number_input("PAY_AMT3", min_value=0, value=5000, step=500)
            PAY_AMT4 = st.number_input("PAY_AMT4", min_value=0, value=5000, step=500)

        with col6:
            PAY_AMT5 = st.number_input("PAY_AMT5", min_value=0, value=5000, step=500)
            PAY_AMT6 = st.number_input("PAY_AMT6", min_value=0, value=5000, step=500)

        submitted = st.form_submit_button("Predecir riesgo")

    if submitted:
        datos = {
            "LIMIT_BAL": LIMIT_BAL,
            "SEX": SEX,
            "EDUCATION": EDUCATION,
            "MARRIAGE": MARRIAGE,
            "AGE": AGE,
            "PAY_0": PAY_1,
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
        input_df = input_df[features_classification]

        clase_predicha = int(modelo_clasificacion.predict(input_df)[0])

        if hasattr(modelo_clasificacion, "predict_proba"):
            prob_default = modelo_clasificacion.predict_proba(input_df)[0][1]
        else:
            prob_default = np.nan

        etiqueta = "Default / Incumplimiento" if clase_predicha == 1 else "Solvente / Pago a tiempo"

        st.success("Predicción generada correctamente.")

        col_result1, col_result2 = st.columns(2)

        with col_result1:
            st.metric(
                label="Clase predicha",
                value=etiqueta
            )

        with col_result2:
            if not np.isnan(prob_default):
                st.metric(
                    label="Probabilidad de default",
                    value=f"{prob_default * 100:.2f}%"
                )
            else:
                st.metric(
                    label="Probabilidad de default",
                    value="No disponible"
                )

        if not np.isnan(prob_default):
            if prob_default >= 0.50:
                st.warning("El cliente presenta un riesgo elevado según el modelo.")
            else:
                st.info("El cliente presenta un riesgo bajo o moderado según el modelo.")

        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(input_df, use_container_width=True)


# ==============================================================================
# 10. EJECUCIÓN SEGÚN LA PÁGINA SELECCIONADA
# ==============================================================================

if pagina == "Inicio":
    pagina_inicio()
elif pagina == "Predicción de viviendas":
    formulario_regresion()
else:
    formulario_clasificacion()