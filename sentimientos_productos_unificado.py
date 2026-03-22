import re
import unicodedata
import warnings
from typing import Iterable, List

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.stem.snowball import SnowballStemmer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
		accuracy_score,
		classification_report,
		confusion_matrix,
		f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ==============================
# 1) Carga de datos (basado en el archivo base)
# ==============================

def cargar_datos() -> pd.DataFrame:
	"""
	Conjunto de reseñas en español para demostrar un sistema integral de
	análisis de sentimientos (positivo, negativo y neutral).
	Incluye lenguaje informal, emoticonos, negaciones y reseñas balanceadas.
	"""
	datos = [
		# Positivas
		("Excelente producto, cumple con todas las expectativas", "positivo"),
		("Increíble, superó mis expectativas", "positivo"),
		("Muy buena compra, funciona perfecto", "positivo"),
		("Me encantó, llegó rápido y en buen estado 😊", "positivo"),
		("Está súper bonito y útil, lo volvería a comprar", "positivo"),
		("La calidad está de lujo, recomendado al 100%", "positivo"),
		("Buenísimo, se siente resistente y práctico", "positivo"),
		("Me gustó mucho, vale totalmente la pena", "positivo"),
		("Todo ok, mejor de lo que esperaba xD", "positivo"),
		("La batería dura bastante, excelente opción", "positivo"),
		("Se escucha muy bien, sonido claro y potente", "positivo"),
		("Justo lo que necesitaba, muy contento con la compra", "positivo"),
		("La atención fue amable y el producto salió muy bueno", "positivo"),
		("Se ve premium y funciona sin fallas", "positivo"),
		("Muy satisfecho, no pensé que estuviera tan bueno", "positivo"),
		("El empaque llegó impecable y el artículo está genial ❤", "positivo"),
		("Está chido, fácil de usar y muy cómodo", "positivo"),
		("Compra recomendada, rendimiento excelente", "positivo"),
		("Me sorprendió para bien, materiales de calidad", "positivo"),
		("La app se conecta rápido y sin problemas", "positivo"),
		("No está nada mal, de hecho me encantó", "positivo"),
		("Se ve pequeño pero rinde muchísimo", "positivo"),
		("Muy útil para el día a día, 10/10", "positivo"),
		("bn producto, sí cumple y hasta más", "positivo"),
		("Todo salió perfecto, volvería a pedirlo", "positivo"),
		("Llegó antes de tiempo, excelente servicio", "positivo"),
		("Material durable y acabado muy bonito", "positivo"),
		("Está padre y no hace ruido raro", "positivo"),
		("Lo probé toda la semana y sigue excelente", "positivo"),
		("La relación calidad-precio es muy buena", "positivo"),

		# Negativas
		("Mala calidad, no lo recomiendo", "negativo"),
		("Pésimo servicio al cliente", "negativo"),
		("No sirve, dejó de funcionar al segundo día", "negativo"),
		("Muy decepcionante, esperaba algo mejor 🙁", "negativo"),
		("Se rompió rápido y se siente barato", "negativo"),
		("Terrible compra, tiré mi dinero", "negativo"),
		("No me gustó nada, viene defectuoso", "negativo"),
		("Está horrible, se traba a cada rato", "negativo"),
		("La batería no dura nada y se calienta mucho", "negativo"),
		("Llegó tarde y encima incompleto", "negativo"),
		("Muy mala experiencia, no volveré a comprar", "negativo"),
		("El material es pésimo, parece pirata", "negativo"),
		("La app no conecta y falla todo el tiempo", "negativo"),
		("Nada que ver con la foto, súper mal", "negativo"),
		("No es práctico, no funciona como prometen", "negativo"),
		("Se escucha fatal, audio saturado", "negativo"),
		("No llegó bien empacado y venía rayado", "negativo"),
		("Muy caro para lo poco que ofrece", "negativo"),
		("No lo compren, está bien chafa", "negativo"),
		("La atención posventa fue nula", "negativo"),
		("Pensé que sería bueno pero para nada", "negativo"),
		("Nunca funcionó correctamente, qué coraje 😠", "negativo"),
		("Se desconfigura solo, pésima estabilidad", "negativo"),
		("Lo usé dos veces y murió", "negativo"),
		("No vale lo que cuesta, cero recomendado", "negativo"),
		("Vino sucio, mal ensamblado y con piezas flojas", "negativo"),
		("q mal producto, falló desde el inicio", "negativo"),
		("No me convenció, la calidad es bajísima", "negativo"),
		("Está bien feo y además lento", "negativo"),
		("Muy mal, jamás lo volvería a pedir", "negativo"),

		# Neutrales
		("Regular, podría ser mejor", "neutral"),
		("Cumple, pero sin destacar", "neutral"),
		("Es aceptable, aunque tiene detalles", "neutral"),
		("Ni bueno ni malo, simplemente funcional", "neutral"),
		("La calidad es normal para el precio", "neutral"),
		("Está bien, pero esperaba un poco más", "neutral"),
		("No está mal, aunque tampoco sorprende", "neutral"),
		("Funciona, pero se siente básico", "neutral"),
		("El diseño es bonito, el rendimiento regular", "neutral"),
		("Sirve para salir del paso", "neutral"),
		("Más o menos, cumple con lo mínimo", "neutral"),
		("No tengo quejas graves, pero tampoco elogios", "neutral"),
		("La entrega fue normal y el producto también", "neutral"),
		("Está correcto, nada especial", "neutral"),
		("No es excelente, no es terrible, solo promedio", "neutral"),
		("Por ahora funciona bien, habrá que ver después", "neutral"),
		("El acabado está ok, la experiencia general regular", "neutral"),
		("Se deja usar, pero no impresiona", "neutral"),
		("tmb está pasable, ni wow ni pésimo", "neutral"),
		("Es un producto estándar, sin novedades", "neutral"),
		("No me fascinó, pero sí cumple", "neutral"),
		("La batería dura lo esperado, nada fuera de lo común", "neutral"),
		("Se instala fácil, aunque el desempeño es promedio", "neutral"),
		("Está equis, funcional sin más", "neutral"),
		("La compra estuvo normal, sin problemas mayores", "neutral"),
		("Correcto para uso ocasional", "neutral"),
		("No me enamoró ni me disgustó", "neutral"),
		("Tiene pros y contras bastante equilibrados", "neutral"),
		("Visualmente bien, en potencia regular", "neutral"),
		("Es usable, pero mejorable", "neutral"),
	]
	return pd.DataFrame(datos, columns=["reseña", "sentimiento"])

# ==============================
# 2) Preprocesamiento de texto
# ==============================

STEMMER = SnowballStemmer("spanish")
NEGACIONES = {
	"no", "nunca", "jamas", "ni", "sin", "nada", "nadie",
	"ningun", "ninguna", "ninguno", "tampoco"
}
STOPWORDS_ES = {
	"a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos",
	"alla", "alli", "ambos", "ante", "antes", "aquel", "aquella", "aquellas",
	"aquello", "aquellos", "aqui", "asi", "aun", "aunque", "bajo", "bastante",
	"bien", "cada", "casi", "como", "con", "contra", "cual", "cuales", "cualquier",
	"cuando", "de", "del", "desde", "donde", "dos", "el", "ella", "ellas", "ello",
	"ellos", "en", "entre", "era", "erais", "eran", "eras", "eres", "es", "esa",
	"esas", "ese", "eso", "esos", "esta", "estaba", "estado", "estais", "estamos",
	"estan", "estar", "estas", "este", "esto", "estos", "fue", "fueron", "fui", "fuimos",
	"ha", "hace", "hacen", "hacer", "hacia", "han", "hasta", "hay", "la", "las",
	"le", "les", "lo", "los", "mas", "me", "mi", "mis", "mucho", "muy", "nada",
	"nos", "nosotros", "o", "otra", "otras", "otro", "otros", "para", "pero", "poco",
	"por", "porque", "que", "quien", "quienes", "se", "sea", "segun", "ser", "si",
	"sin", "sobre", "solo", "son", "soy", "su", "sus", "tambien", "te", "tener", "tengo",
	"ti", "tu", "tus", "un", "una", "unas", "uno", "unos", "usted", "ustedes", "ya",
	"yo", "e", "u", "mi", "mis", "tu", "tus", "su", "sus", "fui", "iba", "ir", "ve",
	"ver", "haber", "he", "hemos", "han", "fue", "era", "eran", "seria", "sido", "estoy",
	"esta", "estan", "estaba", "estarian", "serian", "siendo", "tiene", "tienen", "tenia"
} - NEGACIONES

SLANG_MAP = {
	"q": "que",
	"k": "que",
	"xq": "porque",
	"pq": "porque",
	"xk": "porque",
	"bn": "bien",
	"tmb": "tambien",
	"tb": "tambien",
	"pa": "para",
	"xfa": "por favor",
	"xfaaa": "por favor",
	"pls": "por favor",
	"súper": "super",
	"superrr": "super",
	"chido": "bueno",
	"padre": "bueno",
	"equis": "regular",
	"wow": "sorprendente",
	"ok": "bien",
	"okei": "bien",
	"10/10": "excelente",
	"100%": "excelente",
	"pasable": "regular",
	"chafa": "malo",
}

EMOTICON_PATTERNS = {
	r"(<3|❤|💖|😍|🥰)": " amor positivo ",
	r"(:\)+|:-\)+|=\)+|\bxd+\b|\bjaja+\b|😂|🤣|😊|😀|😄)": " feliz positivo ",
	r"(:\(+|:-\(+|😢|😭|☹|🙁)": " triste negativo ",
	r"(>:\(|😡|🤬|😠)": " enojo negativo ",
}


def quitar_acentos(texto: str) -> str:
	texto = unicodedata.normalize("NFKD", texto)
	return "".join(c for c in texto if not unicodedata.combining(c))

def normalizar_texto(texto: str) -> str:
	texto = texto.lower().strip()

	# URLs, menciones y números
	texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
	texto = re.sub(r"@[\w_]+", " ", texto)

	# Emoticonos / emojis -> palabras de sentimiento
	for patron, reemplazo in EMOTICON_PATTERNS.items():
		texto = re.sub(patron, reemplazo, texto, flags=re.IGNORECASE)

	# Reducir repetición enfática: bueeeno -> bueeno
	texto = re.sub(r"(.)\1{2,}", r"\1\1", texto)

	# Quitar acentos para unificar vocabulario
	texto = quitar_acentos(texto)

	# Expandir jerga / lenguaje informal
	palabras = texto.split()
	expandidas = []
	for palabra in palabras:
		expandidas.append(SLANG_MAP.get(palabra, palabra))
	texto = " ".join(expandidas)

	# Mantener solo letras y espacios (los prefijos NEG_ se agregan después)
	texto = re.sub(r"[^a-z\s]", " ", texto)
	texto = re.sub(r"\s+", " ", texto).strip()
	return texto

def tokenizar_y_expandir_negaciones(texto: str, ventana_negacion: int = 3) -> List[str]:
		tokens = re.findall(r"[a-z]+", texto)

		resultado = []
		negacion_activa = 0

		for token in tokens:
			if token in NEGACIONES:
				resultado.append(token)
				negacion_activa = ventana_negacion
				continue

			if token in STOPWORDS_ES:
				continue

			stem = STEMMER.stem(token)
			if not stem:
				continue

			if negacion_activa > 0:
				resultado.append(f"neg_{stem}")
				negacion_activa -= 1
			else:
				resultado.append(stem)

		return resultado

def preprocesar_texto(texto: str) -> List[str]:
	texto_norm = normalizar_texto(texto)
	return tokenizar_y_expandir_negaciones(texto_norm)


# ==============================
# 3) Extractores de características
# ==============================

class Word2VecVectorizer(BaseEstimator, TransformerMixin):
	"""Transformador compatible con scikit-learn para promediar embeddings Word2Vec."""

	def __init__(
		self,
		vector_size: int = 100,
		window: int = 5,
		min_count: int = 1,
		workers: int = 1,
		epochs: int = 80,
		sg: int = 1,
		seed: int = SEED,
	):
		self.vector_size = vector_size
		self.window = window
		self.min_count = min_count
		self.workers = workers
		self.epochs = epochs
		self.sg = sg
		self.seed = seed
		self.model_ = None

	def _ensure_tokenized(self, X: Iterable) -> List[List[str]]:
		tokenized = []
		for doc in X:
			if isinstance(doc, list):
				tokenized.append(doc)
			elif isinstance(doc, str):
				tokenized.append(doc.split())
			else:
				tokenized.append(list(doc))
		return tokenized

	def fit(self, X, y=None):
		tokenized = self._ensure_tokenized(X)
		self.model_ = Word2Vec(
			sentences=tokenized,
			vector_size=self.vector_size,
			window=self.window,
			min_count=self.min_count,
			workers=self.workers,
			epochs=self.epochs,
			sg=self.sg,
			seed=self.seed,
		)
		return self

	def transform(self, X):
			tokenized = self._ensure_tokenized(X)
			vectores = []

			for tokens in tokenized:
				embeddings = [self.model_.wv[t] for t in tokens if t in self.model_.wv]
				if embeddings:
					vectores.append(np.mean(embeddings, axis=0))
				else:
					vectores.append(np.zeros(self.vector_size))

			return np.vstack(vectores)

# ==============================
# 4) Utilidades de evaluación
# ==============================

def evaluar_modelos_cv(X_tfidf_texto, X_w2v_tokens, y):
	cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
	scoring = {
		"accuracy": "accuracy",
		"precision_macro": "precision_macro",
		"recall_macro": "recall_macro",
		"f1_macro": "f1_macro",
	}

	modelos = {
		"TF-IDF + Naive Bayes": Pipeline([
			("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
			("select", SelectPercentile(score_func=chi2, percentile=70)),
			("clf", MultinomialNB()),
		]),
		"TF-IDF + Regresión Logística": Pipeline([
			("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
			("select", SelectPercentile(score_func=chi2, percentile=70)),
			("clf", LogisticRegression(max_iter=1500, random_state=SEED)),
		]),
		"TF-IDF + LinearSVC": Pipeline([
			("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
			("select", SelectPercentile(score_func=chi2, percentile=70)),
			("clf", LinearSVC(random_state=SEED)),
		]),
		"Word2Vec + Regresión Logística": Pipeline([
			("w2v", Word2VecVectorizer(vector_size=100, epochs=80, workers=1, seed=SEED)),
			("select", SelectPercentile(score_func=f_classif, percentile=80)),
			("clf", LogisticRegression(max_iter=1500, random_state=SEED)),
		]),
		"Word2Vec + LinearSVC": Pipeline([
			("w2v", Word2VecVectorizer(vector_size=100, epochs=80, workers=1, seed=SEED)),
			("select", SelectPercentile(score_func=f_classif, percentile=80)),
			("clf", LinearSVC(random_state=SEED)),
		]),
		"Word2Vec + Random Forest": Pipeline([
			("w2v", Word2VecVectorizer(vector_size=100, epochs=80, workers=1, seed=SEED)),
			("select", SelectPercentile(score_func=f_classif, percentile=80)),
			("clf", RandomForestClassifier(n_estimators=250, random_state=SEED)),
		]),
	}

	resultados = []
	for nombre, pipeline in modelos.items():
		if nombre.startswith("TF-IDF"):
			X = X_tfidf_texto
		else:
			X = X_w2v_tokens

		cv_scores = cross_validate(
			pipeline,
			X,
			y,
			cv=cv,
			scoring=scoring,
			n_jobs=1,
			return_train_score=False,
		)

		fila = {"modelo": nombre}
		for metrica in scoring.keys():
			fila[metrica] = round(float(np.mean(cv_scores[f"test_{metrica}"])), 4)
		resultados.append(fila)

	resultados_df = pd.DataFrame(resultados).sort_values(
		by=["f1_macro", "accuracy"], ascending=False
	).reset_index(drop=True)
	return modelos, resultados_df

def obtener_top_terminos_tfidf(textos_procesados, y, top_n=20):
	vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
	X = vectorizer.fit_transform(textos_procesados)
	selector = SelectPercentile(score_func=chi2, percentile=70)
	selector.fit(X, y)

	nombres = np.array(vectorizer.get_feature_names_out())
	scores = selector.scores_
	indices = np.argsort(scores)[::-1][:top_n]

	return pd.DataFrame({
		"termino": nombres[indices],
		"chi2": np.round(scores[indices], 4),
	})

def entrenar_y_probar_mejor_modelo(modelos, nombre_mejor, X_tfidf_texto, X_w2v_tokens, y):
	if nombre_mejor.startswith("TF-IDF"):
		X = X_tfidf_texto
	else:
		X = X_w2v_tokens

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.2, stratify=y, random_state=SEED
	)

	modelo = modelos[nombre_mejor]
	modelo.fit(X_train, y_train)
	y_pred = modelo.predict(X_test)

	metricas = {
		"accuracy": round(accuracy_score(y_test, y_pred), 4),
		"f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
	}

	reporte = classification_report(y_test, y_pred, digits=4)
	matriz = confusion_matrix(y_test, y_pred, labels=["positivo", "neutral", "negativo"])
	return modelo, metricas, reporte, matriz, X_test, y_test, y_pred

# ==============================
# 5) Ejecución principal
# ==============================

def main():
	df = cargar_datos()
	print("=" * 90)
	print("SISTEMA COMPLETO DE ANÁLISIS DE SENTIMIENTOS PARA RESEÑAS DE PRODUCTOS EN ESPAÑOL")
	print("=" * 90)
	print("\nDatos cargados (primeras 10 filas):")
	print(df.head(10).to_string(index=False))

	# Preprocesamiento
	df["tokens"] = df["reseña"].apply(preprocesar_texto)
	df["texto_procesado"] = df["tokens"].apply(lambda toks: " ".join(toks))

	print("\nDistribución de clases:")
	print(df["sentimiento"].value_counts().to_string())

	print("\nEjemplos de preprocesamiento:")
	for i, fila in df.head(8).iterrows():
		print(f"- Original : {fila['reseña']}")
		print(f"  Procesado: {fila['tokens']}")

	X_tfidf_texto = df["texto_procesado"].tolist()
	X_w2v_tokens = df["tokens"].tolist()
	y = df["sentimiento"].values

	# Selección de características interpretables para TF-IDF
	top_terminos = obtener_top_terminos_tfidf(X_tfidf_texto, y, top_n=20)
	print("\nTop 20 características TF-IDF más relevantes (chi-cuadrada):")
	print(top_terminos.to_string(index=False))

	# Comparación de modelos y vectorizaciones
	modelos, resultados_cv = evaluar_modelos_cv(X_tfidf_texto, X_w2v_tokens, y)
	print("\nComparación de esquemas de vectorización y clasificadores (validación cruzada 5-fold):")
	print(resultados_cv.to_string(index=False))

	resumen_vect = (
		resultados_cv.assign(vectorizacion=resultados_cv["modelo"].str.extract(r"^(TF-IDF|Word2Vec)"))
		.groupby("vectorizacion")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]]
		.mean()
		.round(4)
		.reset_index()
	)
	print("\nResumen promedio por esquema de vectorización:")
	print(resumen_vect.to_string(index=False))

	nombre_mejor = resultados_cv.iloc[0]["modelo"]
	print(f"\nMejor modelo según F1 macro: {nombre_mejor}")

	modelo_final, metricas, reporte, matriz, _, _, _ = entrenar_y_probar_mejor_modelo(
		modelos, nombre_mejor, X_tfidf_texto, X_w2v_tokens, y
	)

	print("\nMétricas del mejor modelo en el conjunto de prueba:")
	for nombre, valor in metricas.items():
		print(f"- {nombre}: {valor}")

	print("\nReporte de clasificación:")
	print(reporte)

	print("Matriz de confusión [filas=real, columnas=predicción] en orden:")
	print("[positivo, neutral, negativo]")
	print(matriz)

	# Demostración final de predicción con nuevos textos
	nuevos_textos = [
		"Me encantó, está padrísimo y funciona excelente 😊",
		"No sirve para nada, qué compra tan mala",
		"Cumple con lo básico, nada especial",
		"No está nada mal, pero tampoco wow",
		"La batería no dura y el material se siente chafa",
	]

	nuevos_tokens = [preprocesar_texto(t) for t in nuevos_textos]
	if nombre_mejor.startswith("TF-IDF"):
		nuevas_entradas = [" ".join(t) for t in nuevos_tokens]
	else:
		nuevas_entradas = nuevos_tokens

	predicciones = modelo_final.predict(nuevas_entradas)
	print("\nPredicciones de ejemplo:")
	for texto, tokens, pred in zip(nuevos_textos, nuevos_tokens, predicciones):
		print(f"- Texto     : {texto}")
		print(f"  Tokens    : {tokens}")
		print(f"  Predicción: {pred}")

	print("\nProceso finalizado correctamente.")

if __name__ == "__main__":
	main()