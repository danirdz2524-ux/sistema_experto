import os
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for
from utils.data_loader import cargar_datos, obtener_info_dataset, obtener_estadisticas
from utils.model_trainer import entrenar_modelo
from utils.model_predictor import predecir
from utils.clustering import kmeans_analisis
from utils.llm_explainer import explicar_clasificacion

load_dotenv()

app = Flask(__name__)
app.secret_key = 'sistema_experto_iris_secret_key'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/explorador')
def explorador():
    df = cargar_datos()
    info = obtener_info_dataset(df)
    estadisticas = obtener_estadisticas(df)
    tabla_html = df.head(10).to_html(classes='table table-striped table-hover', index=False)

    # Gráfico de distribución de especies
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import io, base64

    fig, ax = plt.subplots(figsize=(6, 4))
    colores = ['#4CAF50', '#2196F3', '#FF9800']
    df['species'].value_counts().plot(kind='bar', ax=ax, color=colores, alpha=0.8, edgecolor='white')
    ax.set_title('Distribución de Especies')
    ax.set_xlabel('Especie')
    ax.set_ylabel('Cantidad')
    ax.tick_params(axis='x', rotation=0)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    grafico_especies = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    return render_template('explorador.html',
                           tabla_html=tabla_html,
                           info=info,
                           estadisticas=estadisticas,
                           grafico_especies=grafico_especies)


@app.route('/entrenamiento', methods=['GET', 'POST'])
def entrenamiento():
    if request.method == 'POST':
        algoritmo = request.form.get('algoritmo', 'ID3')
        holdout = request.form.get('holdout', '70/30')

        modelo, metricas = entrenar_modelo(algoritmo, holdout)

        return render_template('entrenamiento.html',
                               metricas=metricas,
                               entrenado=True)

    return render_template('entrenamiento.html', entrenado=False)


@app.route('/clasificacion', methods=['GET', 'POST'])
def clasificacion():
    if request.method == 'POST':
        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])
        modelo_seleccionado = request.form.get('modelo', 'ID3')

        clase, confianza, reglas = predecir(
            [sepal_length, sepal_width, petal_length, petal_width],
            modelo_seleccionado
        )

        explicacion = explicar_clasificacion(
            clase, petal_length, petal_width, sepal_length, sepal_width,
            modelo_seleccionado
        )

        return render_template('clasificacion.html',
                               clase=clase,
                               confianza=confianza,
                               reglas=reglas,
                               explicacion=explicacion,
                               datos={
                                   'sepal_length': sepal_length,
                                   'sepal_width': sepal_width,
                                   'petal_length': petal_length,
                                   'petal_width': petal_width,
                                   'modelo': modelo_seleccionado
                               })

    return render_template('clasificacion.html', clase=None)


@app.route('/clustering')
def clustering():
    resultados = kmeans_analisis()
    return render_template('clustering.html', resultados=resultados)


if __name__ == '__main__':
    os.makedirs('modelos', exist_ok=True)
    app.run(debug=True)
