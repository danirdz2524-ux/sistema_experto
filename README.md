# Sistema Experto para Clasificación de Iris

Aplicación web construida con Flask que funciona como un sistema experto para la clasificación de la especie Iris (*Iris setosa*, *Iris versicolor*, *Iris virginica*), utilizando modelos de Machine Learning y un LLM para explicar los resultados.

## Funcionalidades

- **Explorador de Datos**: Visualización y análisis del dataset Iris
- **Entrenamiento de Modelos**: Entrena modelos ID3 (Árbol de Decisión) y KNN con diferentes configuraciones
- **Clasificación**: Clasifica nuevas muestras con explicación del LLM (Groq)
- **Clustering**: Análisis de agrupamiento con K-Means y visualización PCA
- **Modo Claro/Oscuro**: Toggle de tema con persistencia en localStorage

## Modelos de ML

| Modelo | Tipo | Descripción |
|--------|------|-------------|
| ID3 | Supervisado | Árbol de Decisión con criterio de entropía |
| KNN | Supervisado | K-Vecinos Más Cercanos (k=5) |
| K-Means | No supervisado | Agrupamiento con método del codo |

## Instalación

```bash
# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Configurar variable de entorno
# Crear archivo .env con:
# GROQ_API_KEY=tu_api_key_aqui
```

## Ejecución

```bash
python app.py
```

La aplicación estará disponible en `http://localhost:5000`

## Estructura del Proyecto

```
sistema_experto_iris/
├── app.py                    # Punto de entrada Flask
├── requirements.txt          # Dependencias
├── .env                      # Variables de entorno
├── modelos/                  # Modelos entrenados (.joblib)
├── static/
│   ├── css/style.css         # Estilos (tonos verdes)
│   └── js/script.js          # JavaScript (toggle tema)
├── templates/                # Plantillas HTML
├── utils/                    # Módulos de utilidad
│   ├── data_loader.py        # Carga del dataset
│   ├── model_trainer.py      # Entrenamiento de modelos
│   ├── model_predictor.py    # Predicciones
│   ├── clustering.py         # K-Means y PCA
│   ├── llm_explainer.py      # Integración con Groq
│   └── metrics.py            # Métricas de evaluación
└── data/
    └── fisheriris.csv        # Dataset Iris
```

## API Keys

Obtener una API key de Groq en: https://console.groq.com

Configurar en el archivo `.env`:
```
GROQ_API_KEY=gsk_tu_api_key_aqui
```

## Tecnologías

- **Backend**: Flask 3.0
- **ML**: scikit-learn 1.4
- **Visualización**: Matplotlib, Seaborn
- **LLM**: Groq (Llama 3.3 70B)
- **Frontend**: Bootstrap 5, Bootstrap Icons
- **Dataset**: Fisher Iris (150 registros, 4 features, 3 clases)

## Créditos

- Dataset: Ronald Fisher (1936)
- API de LLM: Groq
