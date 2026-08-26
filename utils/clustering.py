import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
import io
import base64


def _fig_to_base64(fig):
    """Convierte una figura de matplotlib a base64."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


def kmeans_analisis():
    """Realiza análisis de K-Means y retorna resultados."""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Método del codo
    wcss = []
    K = range(1, 11)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    # Encontrar k óptimo con método del codo (distancia punto a línea)
    x1, y1 = 1, wcss[0]
    x2, y2 = 10, wcss[-1]
    A = y2 - y1
    B = x1 - x2
    C = x2 * y1 - x1 * y2
    distancias = []
    for i, k in enumerate(K):
        dist = abs(A * k + B * wcss[i] + C) / np.sqrt(A**2 + B**2)
        distancias.append(dist)
    k_optimo = K[np.argmax(distancias)]

    # Gráfica del codo
    fig_codo, ax_codo = plt.subplots(figsize=(8, 5))
    ax_codo.plot(list(K), wcss, 'o-', color='#4CAF50', linewidth=2, markersize=8)
    ax_codo.axvline(x=k_optimo, color='#E8530E', linestyle='--', label=f'k óptimo = {k_optimo}')
    ax_codo.set_xlabel('Número de Clusters (k)')
    ax_codo.set_ylabel('WCSS (Inercia)')
    ax_codo.set_title('Método del Codo para k Óptimo')
    ax_codo.legend()
    ax_codo.grid(True, alpha=0.3)
    codo_img = _fig_to_base64(fig_codo)

    # K-Means con k óptimo
    kmeans_final = KMeans(n_clusters=k_optimo, random_state=42, n_init=10)
    y_kmeans = kmeans_final.fit_predict(X_scaled)

    # PCA para visualización 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig_pca, ax_pca = plt.subplots(figsize=(8, 6))
    colores = ['#4CAF50', '#2196F3', '#FF9800']
    for i in range(k_optimo):
        mask = y_kmeans == i
        ax_pca.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=colores[i % len(colores)], label=f'Cluster {i + 1}',
                       alpha=0.7, s=60, edgecolors='white', linewidths=0.5)

    centroides_pca = pca.transform(kmeans_final.cluster_centers_)
    ax_pca.scatter(centroides_pca[:, 0], centroides_pca[:, 1],
                   c='red', marker='X', s=200, edgecolors='black', linewidths=1.5,
                   label='Centroides')

    ax_pca.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varianza)')
    ax_pca.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varianza)')
    ax_pca.set_title(f'Proyección PCA 2D con {k_optimo} Clusters')
    ax_pca.legend()
    ax_pca.grid(True, alpha=0.3)
    pca_img = _fig_to_base64(fig_pca)

    # Distribución real vs clusters
    iris_real = load_iris()
    df_temp = pd.DataFrame({'real': iris_real.target_names[iris_real.target],
                            'cluster': y_kmeans})

    fig_dist, axes = plt.subplots(1, 2, figsize=(12, 5))
    pd.crosstab(df_temp['real'], df_temp['cluster']).plot(kind='bar', ax=axes[0],
                                                          color=colores[:k_optimo], alpha=0.8)
    axes[0].set_title('Distribución Real')
    axes[0].set_xlabel('Especie')
    axes[0].set_ylabel('Cantidad')
    axes[0].tick_params(axis='x', rotation=45)

    df_temp['cluster'].value_counts().sort_index().plot(kind='bar', ax=axes[1],
                                                         color=colores[:k_optimo], alpha=0.8)
    axes[1].set_title('Distribución por Clusters K-Means')
    axes[1].set_xlabel('Cluster')
    axes[1].set_ylabel('Cantidad')
    axes[1].tick_params(axis='x', rotation=0)
    fig_dist.tight_layout()
    dist_img = _fig_to_base64(fig_dist)

    return {
        'k_optimo': k_optimo,
        'wcss': wcss,
        'codo_img': codo_img,
        'pca_img': pca_img,
        'dist_img': dist_img,
    }
