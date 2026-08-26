import os
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import export_text


def _obtener_modelo(nombre_modelo):
    """Carga un modelo guardado desde la carpeta modelos/."""
    base_dir = os.path.dirname(os.path.dirname(__file__))
    path = os.path.join(base_dir, 'modelos', nombre_modelo)
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def predecir(caracteristicas, modelo_seleccionado):
    """
    Realiza una predicción con el modelo seleccionado.
    Retorna: (clase, confianza, reglas)
    """
    if modelo_seleccionado == 'ID3':
        modelo = _obtener_modelo('modelo_id3_iris.joblib')
    else:
        modelo = _obtener_modelo('modelo_knn_iris.joblib')

    if modelo is None:
        return None, None, "Modelo no encontrado. Entrene el modelo primero."

    base_dir = os.path.dirname(os.path.dirname(__file__))
    csv_path = os.path.join(base_dir, 'data', 'fisheriris.csv')
    df = pd.read_csv(csv_path)
    feature_names = [c for c in df.columns if c != 'species']

    X = pd.DataFrame([caracteristicas], columns=feature_names)
    clase = modelo.predict(X)[0]

    confianza = None
    if hasattr(modelo, 'predict_proba'):
        probabilidades = modelo.predict_proba(X)[0]
        confianza = round(float(max(probabilidades)) * 100, 2)

    reglas = None
    if modelo_seleccionado == 'ID3':
        base_dir = os.path.dirname(os.path.dirname(__file__))
        csv_path = os.path.join(base_dir, 'data', 'fisheriris.csv')
        df = pd.read_csv(csv_path)
        feature_names = [c for c in df.columns if c != 'species']
        reglas = export_text(modelo, feature_names=feature_names)

    return clase, confianza, reglas
