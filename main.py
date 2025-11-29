from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import json
import os

# Directorio base del proyecto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cargar artefactos del modelo
# Asegúrate de copiar estos archivos a la misma carpeta:
# - scaler_modelo.pkl
# - modelo_logistico.pkl
# - calibrador_pd.pkl
# - columnas_onehot.json

scaler = joblib.load(os.path.join(BASE_DIR, "scaler_modelo.pkl"))
modelo_logistico = joblib.load(os.path.join(BASE_DIR, "modelo_logistico.pkl"))
calibrador_pd = joblib.load(os.path.join(BASE_DIR, "calibrador_pd.pkl"))

with open(os.path.join(BASE_DIR, "columnas_onehot.json"), "r", encoding="utf-8") as f:
    columnas_modelo = json.load(f)

# Cut-off definido en tu notebook
CUTOFF_PD = 0.2143

# Columnas categóricas originales que se codifican con one-hot
CAT_COLS = ["Ciudad", "Grado_Escolaridad", "Tipo_Empleo", "Rango_Edad"]

class ClienteEntrada(BaseModel):
    Edad: int
    Ciudad: str
    Grado_Escolaridad: str
    Tipo_Empleo: str
    Nivel_Endeudamiento: float
    Score_Credito: float
    Antiguedad_Empleo: float
    Rango_Edad: str
    Endeudamiento_Alto: int
    Ingreso_Log: float

class ScoreSalida(BaseModel):
    pd_calibrada: float
    score: float
    decision: str

app = FastAPI(
    title="API Scoring Riesgo Crediticio",
    version="1.0.0",
    description="Servicio REST para cálculo de PD y score de riesgo crediticio."
)

def preparar_features(entrada: ClienteEntrada) -> pd.DataFrame:
    """Convierte la entrada en DataFrame, aplica one-hot encoding
    y asegura el orden correcto de columnas para el modelo."""
    df = pd.DataFrame([entrada.dict()])
    df_dummies = pd.get_dummies(df, columns=CAT_COLS, prefix_sep="_")

    # Asegurar que existan todas las columnas esperadas por el modelo
    for col in columnas_modelo:
        if col not in df_dummies.columns:
            df_dummies[col] = 0

    # Reordenar columnas exactamente como en el entrenamiento
    df_dummies = df_dummies[columnas_modelo]

    return df_dummies

def scorear_cliente(entrada: ClienteEntrada):
    df_model = preparar_features(entrada)
    X_scaled = scaler.transform(df_model)

    # Probabilidad de default calibrada
    pd_cal = float(calibrador_pd.predict_proba(X_scaled)[:, 1][0])

    # Score 0-1000 (mientras mayor, menor riesgo)
    score = float((1.0 - pd_cal) * 1000)

    # Decisión basada en el cut-off de PD
    decision = "APROBAR" if pd_cal < CUTOFF_PD else "RECHAZAR"

    return pd_cal, score, decision

@app.get("/")
def read_root():
    return {"mensaje": "API Scoring OK. Usa /docs para probar."}

@app.post("/score", response_model=ScoreSalida)
def obtener_score(cliente: ClienteEntrada):
    pd_cal, score, decision = scorear_cliente(cliente)
    return ScoreSalida(
        pd_calibrada=pd_cal,
        score=score,
        decision=decision
    )
