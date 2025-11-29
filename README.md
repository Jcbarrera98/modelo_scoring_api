# API Scoring de Riesgo Crediticio

Esta carpeta está lista como proyecto base para desplegar tu modelo de scoring en Render.

## Archivos incluidos

- `main.py`: código de la API construida con FastAPI.
- `requirements.txt`: dependencias de Python.

## Archivos que DEBES agregar tú en esta misma carpeta antes de subirlo a GitHub / Render

- `scaler_modelo.pkl`
- `modelo_logistico.pkl`
- `calibrador_pd.pkl`
- `columnas_onehot.json`

Puedes copiarlos desde tu proyecto original (la carpeta o ZIP de PROYECTO MODELO DE RIESGO).

## Ejecución local

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Luego abre en el navegador:

- Documentación interactiva (Swagger): http://127.0.0.1:8000/docs
