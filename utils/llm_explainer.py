import os
from dotenv import load_dotenv
from groq import Groq

# Cargar variables de entorno
load_dotenv()

# Cliente de Groq (sin proxies para evitar errores)
client = Groq(
    api_key=os.getenv('GROQ_API_KEY'),
    http_client=None
)

def explicar_clasificacion(tipo_planta, petal_length, petal_width, sepal_length, sepal_width, modelo_usado):
    """
    Genera un dictamen botánico profesional en formato HTML usando Groq.
    """
    prompt = f"""
Eres un botánico experto especializado en la clasificación de Iris. Genera un dictamen profesional en HTML.

La planta fue clasificada como: {tipo_planta}
Modelo utilizado: {modelo_usado}

Características medidas:
- Longitud del pétalo: {petal_length} cm
- Ancho del pétalo: {petal_width} cm
- Longitud del sépalo: {sepal_length} cm
- Ancho del sépalo: {sepal_width} cm

Rangos típicos por especie:
- Iris setosa: Petal Length (1.0-1.9), Petal Width (0.1-0.6), Sepal Length (4.3-5.8), Sepal Width (2.3-4.4)
- Iris versicolor: Petal Length (3.0-5.1), Petal Width (1.0-1.8), Sepal Length (4.9-7.0), Sepal Width (2.0-3.4)
- Iris virginica: Petal Length (4.5-6.9), Petal Width (1.4-2.5), Sepal Length (4.9-7.9), Sepal Width (2.2-3.8)

Devuelve SOLO HTML con esta estructura exacta (sin ```html, sin marcadores de código):

<h4>Justificación</h4>
<p>Explica por qué estas características corresponden a {tipo_planta}.</p>
<ul>
<li>Punto 1: Análisis de las características con rangos típicos</li>
<li>Punto 2: Comparación con las otras especies</li>
<li>Punto 3: Confianza de la decisión</li>
</ul>

<h4>Análisis Crítico de Anomalías</h4>
<div class="anomaly-warning">
<p>Identifica si alguna medida es atípica o fuera de rango. Si no hay anomalías, indica que todas las medidas son consistentes.</p>
</div>

Responde en español, de forma profesional y detallada. Sé conciso pero completo.
"""

    modelos_a_probar = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.6-27b",
        "openai/gpt-oss-20b",
        "mixtral-8x7b-32768"
    ]

    ultimo_error = None

    for model in modelos_a_probar:
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=800,
            )
            return completion.choices[0].message.content

        except Exception as e:
            ultimo_error = e
            print(f"Error con modelo {model}: {e}")
            continue

    return f"""<h4>Justificación</h4>
<p>La planta fue clasificada como <strong>{tipo_planta}</strong> basándose en sus características:</p>
<ul>
<li>Longitud del pétalo: {petal_length} cm</li>
<li>Ancho del pétalo: {petal_width} cm</li>
<li>Longitud del sépalo: {sepal_length} cm</li>
<li>Ancho del sépalo: {sepal_width} cm</li>
</ul>
<p>Para {tipo_planta}, estos valores son consistentes con los rangos típicos de la especie.</p>

<h4>Análisis Crítico de Anomalías</h4>
<div class="anomaly-warning">
<p><strong>Error técnico:</strong> No se pudo generar la explicación automática. {str(ultimo_error)}</p>
</div>
"""
