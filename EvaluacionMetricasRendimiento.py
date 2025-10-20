# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 05:22:25 2025

@author: :====Postgraduante: Mateo Delgado====:
"""

# 1. Importar librerías
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import nltk
import re
import time

# Descargar stopwords si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 2. Cargar el dataset
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# 3. Preprocesamiento de texto
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r'\d+', ' ', texto)  # eliminar números
    texto = re.sub(r'[^\w\s]', ' ', texto)  # eliminar signos de puntuación
    texto = re.sub(r'\s+', ' ', texto)  # eliminar espacios extra
    return texto.strip()

# Unir asunto y contenido, limpiar texto
df['texto_completo'] = (df['Asunto del correo recibido'].fillna('') + ' ' +
                        df['Contenido del mensaje'].fillna('')).apply(limpiar_texto)

# Convertir la columna objetivo a binaria
df['sospechoso'] = df['¿Considera este correo sospechoso?'].str.strip().str.upper().map({'SI':1, 'NO':0})

# Eliminar filas con valores nulos en las variables clave
df = df.dropna(subset=['texto_completo', 'sospechoso'])

# 4. División de datos
X = df['texto_completo']
y = df['sospechoso']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Obtener stopwords en español
spanish_stopwords = stopwords.words('spanish')

# 6. Pipeline de NLP + ML
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=4000,         # Más features para captar patrones sutiles
        ngram_range=(1,2),         # Unigramas y bigramas
        stop_words=spanish_stopwords
    )),
    ('xgb', XGBClassifier(
        n_estimators=350,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    ))
])

# 7. Entrenamiento y medición de tiempo
start_train = time.time()
pipeline.fit(X_train, y_train)
end_train = time.time()
train_time = end_train - start_train

# 8. Evaluación y medición de tiempo de predicción
start_pred = time.time()
y_pred = pipeline.predict(X_test)
end_pred = time.time()
pred_time = end_pred - start_pred
avg_pred_time = pred_time / len(X_test)

# 9. Resultados y métricas
print("=== Matriz de confusión ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Reporte de Clasificación ===")
print(classification_report(y_test, y_pred, digits=4))

print("\n=== Métricas principales ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

print(f"\nTiempo de entrenamiento del modelo: {train_time:.4f} segundos")
print(f"Tiempo total de predicción en test: {pred_time:.4f} segundos")
print(f"Tiempo promedio de predicción por correo: {avg_pred_time*1000:.2f} ms")

# 10. Uso del modelo (ejemplo)
nuevo_correo = ["¡Gana dinero fácil! Haz clic aquí para reclamar tu premio ahora."]
start_single_pred = time.time()
prediccion = pipeline.predict(nuevo_correo)
end_single_pred = time.time()
single_pred_time = (end_single_pred - start_single_pred) * 1000  # en milisegundos

print("\n¿Es sospechoso el nuevo correo?:", "SI" if prediccion[0] == 1 else "NO")
print(f"Tiempo de respuesta para un correo nuevo: {single_pred_time:.2f} ms")
