import pandas as pd
from sklearn.datasets import load_iris
import os


def cargar_datos():
    """Carga el dataset Iris. Si no existe el CSV, lo genera desde sklearn."""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    csv_path = os.path.join(data_dir, 'fisheriris.csv')

    if not os.path.exists(csv_path):
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
        os.makedirs(data_dir, exist_ok=True)
        df.to_csv(csv_path, index=False)

    return pd.read_csv(csv_path)


def obtener_info_dataset(df):
    """Retorna información resumida del dataset."""
    info = {
        'num_registros': len(df),
        'num_columnas': len(df.columns),
        'columnas': list(df.columns),
        'tipos_datos': df.dtypes.to_dict(),
        'valores_nulos': df.isnull().sum().to_dict(),
        'especies': df['species'].value_counts().to_dict(),
    }
    return info


def obtener_estadisticas(df):
    """Retorna estadísticas descriptivas del dataset."""
    return df.describe().to_dict()
