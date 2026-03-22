# Sistema de análisis de sentimientos para reseñas de productos en español

Este proyecto implementa un sistema completo de **análisis de sentimientos** para reseñas de productos en español, desarrollado en un solo archivo de Python: `sentimientos_productos_unificado.py`.

El objetivo es clasificar reseñas en tres categorías:

- **positivo**
- **neutral**
- **negativo**

El script fue diseñado como una solución académica y demostrativa para una actividad de **Procesamiento del Lenguaje Natural (PLN)**, integrando en un solo flujo las etapas de preprocesamiento, extracción de características, modelado y evaluación.

---

## Características principales

### 1. Preprocesamiento de texto

El script incluye un pipeline de limpieza y normalización enfocado en reseñas en español:

- conversión a minúsculas
- eliminación de URLs, menciones y caracteres no relevantes
- normalización de acentos
- reducción de repeticiones enfáticas (`bueeeno` → `bueeno`)
- manejo de **emoticonos y emojis**
- tratamiento de **lenguaje informal y abreviaciones**
- eliminación de stopwords en español
- stemming con `SnowballStemmer`
- **expansión de negaciones** mediante prefijos `neg_`

Ejemplos:

- `No sirve para nada` → tokens con rastro de negación
- `Me encantó :)` → conversión de emoticono a señal positiva
- `q mal producto` → expansión de jerga informal

---

### 2. Extracción de características

Se implementan dos enfoques de vectorización:

#### TF-IDF

- unigramas y bigramas
- ponderación `sublinear_tf`
- selección de características con **chi-cuadrada**

#### Word2Vec

- embeddings entrenados sobre el corpus del proyecto
- promedio de vectores por reseña
- selección de características con `f_classif`

Además, el script muestra las características más relevantes obtenidas con TF-IDF.

---

### 3. Modelado y evaluación

Se entrenan y comparan múltiples clasificadores:

#### Con TF-IDF

- Multinomial Naive Bayes
- Regresión Logística
- LinearSVC

#### Con Word2Vec

- Regresión Logística
- LinearSVC
- Random Forest

La evaluación incluye:

- **validación cruzada estratificada de 5 folds**
- `accuracy`
- `precision_macro`
- `recall_macro`
- `f1_macro`
- matriz de confusión
- reporte de clasificación

Finalmente, el script selecciona el mejor modelo según **F1 macro** y realiza predicciones de ejemplo sobre nuevas reseñas.

---

## Estructura del proyecto

```text
.
├── sentimientos_productos_unificado.py
└── README.md
```

---

## Requisitos

Instala las dependencias necesarias antes de ejecutar el script.

```bash
pip install numpy pandas scikit-learn gensim nltk
```

> Nota: el script usa `SnowballStemmer` de NLTK, por lo que no requiere descargar modelos grandes como spaCy.

---

## Cómo ejecutar

Ejecuta el archivo directamente con Python:

```bash
python sentimientos_productos_unificado.py
```

---

## Flujo general del script

El programa sigue este proceso:

1. carga un conjunto de reseñas en español
2. aplica preprocesamiento y tokenización
3. genera una versión procesada del texto
4. calcula las características más relevantes con TF-IDF
5. entrena varios modelos con TF-IDF y Word2Vec
6. compara su rendimiento con validación cruzada
7. selecciona el mejor modelo
8. evalúa el mejor modelo con un conjunto de prueba
9. realiza predicciones con nuevas reseñas

---

## Ejemplo de salida esperada

Al ejecutarlo, el script imprime información como:

- primeras filas del conjunto de datos
- distribución de clases
- ejemplos de preprocesamiento
- top de características relevantes
- tabla comparativa de modelos
- resumen por vectorización
- mejor modelo encontrado
- métricas finales
- matriz de confusión
- predicciones sobre nuevas reseñas

---

## Dataset

El conjunto de datos está definido dentro del mismo script y contiene reseñas de ejemplo en español con tres etiquetas:

- `positivo`
- `neutral`
- `negativo`

Incluye lenguaje cotidiano, informalidades, expresiones coloquiales, negaciones y emoticonos para simular escenarios reales de reseñas de productos.

---

## Archivo principal

### `sentimientos_productos_unificado.py`

Contiene toda la implementación del sistema:

- carga de datos
- funciones de normalización
- tokenización y expansión de negaciones
- vectorización TF-IDF
- transformador personalizado Word2Vec
- entrenamiento de clasificadores
- validación cruzada
- evaluación final y predicción

---

## Propósito académico

Este proyecto fue elaborado para demostrar de forma práctica los conceptos de:

- preprocesamiento de texto
- representación numérica del lenguaje
- selección de características
- clasificación supervisada
- evaluación de modelos de PLN

También sirve como base para futuras mejoras, por ejemplo:

- usar un dataset externo en CSV
- agregar lematización completa con spaCy
- incorporar modelos preentrenados en español
- exportar resultados a CSV o Excel
- construir una interfaz web para probar reseñas en tiempo real

