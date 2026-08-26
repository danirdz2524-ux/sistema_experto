import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64


def calcular_metricas(y_true, y_pred):
    """Calcula métricas de evaluación del modelo."""
    return {
        'accuracy': round(accuracy_score(y_true, y_pred), 4),
        'f1_macro': round(f1_score(y_true, y_pred, average='macro'), 4),
        'report': classification_report(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def generar_grafica_confusion(cm, clases):
    """Genera heatmap de matriz de confusión en base64."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=clases, yticklabels=clases, ax=ax)
    ax.set_xlabel('Predicho')
    ax.set_ylabel('Real')
    ax.set_title('Matriz de Confusión')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img
