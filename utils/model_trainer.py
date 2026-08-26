import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io
import base64
import os


def _fig_to_base64(fig):
    """Convierte una figura de matplotlib a base64 para mostrar en HTML."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


def _generar_arbol_decision(modelo, feature_names, class_names):
    """Genera la imagen del árbol de decisión como base64."""
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        modelo,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        ax=ax,
        fontsize=10,
        impurity=True,
        proportion=False,
        precision=2,
    )
    ax.set_title('Árbol de Decisión - ID3 (Entropía)', fontsize=16, fontweight='bold', pad=20)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _generar_curva_aprendizaje(modelo, X_train, y_train):
    """Genera la curva de aprendizaje del modelo."""
    train_sizes, train_scores, val_scores = learning_curve(
        modelo, X_train, y_train, cv=5,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy', n_jobs=-1
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_scores.mean(axis=1), 'o-', color='#4CAF50', label='Entrenamiento')
    ax.plot(train_sizes, val_scores.mean(axis=1), 'o-', color='#E8530E', label='Validación')
    ax.fill_between(train_sizes, train_scores.mean(axis=1) - train_scores.std(axis=1),
                     train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.1, color='#4CAF50')
    ax.fill_between(train_sizes, val_scores.mean(axis=1) - val_scores.std(axis=1),
                     val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.1, color='#E8530E')
    ax.set_xlabel('Tamaño del dataset de entrenamiento')
    ax.set_ylabel('Exactitud (Accuracy)')
    ax.set_title('Curva de Aprendizaje')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    return _fig_to_base64(fig)


def _generar_matriz_confusion(cm, clases):
    """Genera un heatmap de la matriz de confusión."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=clases, yticklabels=clases, ax=ax)
    ax.set_xlabel('Predicho')
    ax.set_ylabel('Real')
    ax.set_title('Matriz de Confusión')

    return _fig_to_base64(fig)


def entrenar_modelo(algoritmo, holdout):
    """Entrena un modelo y retorna las métricas."""
    base_dir = os.path.dirname(os.path.dirname(__file__))
    csv_path = os.path.join(base_dir, 'data', 'fisheriris.csv')
    df = pd.read_csv(csv_path)

    X = df.drop(columns=['species'])
    y = df['species']

    test_size = float(holdout.split('/')[1]) / 100
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    if algoritmo == 'ID3':
        modelo = DecisionTreeClassifier(criterion='entropy', random_state=42)
    else:
        modelo = KNeighborsClassifier(n_neighbors=5)

    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    report = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    clases = sorted(y.unique())
    matriz_img = _generar_matriz_confusion(cm, clases)
    curva_img = _generar_curva_aprendizaje(modelo, X_train, y_train)

    nombre = f'modelo_{algoritmo.lower()}_iris.joblib'
    modelo_dir = os.path.join(base_dir, 'modelos')
    os.makedirs(modelo_dir, exist_ok=True)
    modelo_path = os.path.join(modelo_dir, nombre)
    joblib.dump(modelo, modelo_path)

    reglas = None
    arbol_img = None
    if algoritmo == 'ID3':
        reglas = export_text(modelo, feature_names=list(X.columns))
        arbol_img = _generar_arbol_decision(
            modelo, list(X.columns), list(clases)
        )

    return modelo, {
        'accuracy': round(accuracy, 4),
        'f1_macro': round(f1, 4),
        'report': report,
        'report_text': report_text,
        'confusion_matrix': cm.tolist(),
        'matriz_img': matriz_img,
        'curva_img': curva_img,
        'arbol_img': arbol_img,
        'modelo_path': modelo_path,
        'algoritmo': algoritmo,
        'holdout': holdout,
        'reglas_arbol': reglas,
    }
