# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 05:22:25 2025

@author: :====Postgraduante: Mateo Delgado====:
"""

# 1. Importar librerías
import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time
import matplotlib.pyplot as plt

# Descargar stopwords si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 2. Cargar el dataset
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# 3. Preprocesamiento de texto
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r'\d+', ' ', texto)
    texto = re.sub(r'[^\w\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto)
    return texto.strip()

df['texto_completo'] = (df['Asunto del correo recibido'].fillna('') + ' ' +
                        df['Contenido del mensaje'].fillna('')).apply(limpiar_texto)
df['sospechoso'] = df['¿Considera este correo sospechoso?'].str.strip().str.upper().map({'SI':1, 'NO':0})
df = df.dropna(subset=['texto_completo', 'sospechoso'])

# 4. División de datos
X = df['texto_completo']
y = df['sospechoso']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# 5. Modelo tradicional: Naive Bayes
pipeline_nb = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=2000,
        ngram_range=(1,2),
        stop_words=spanish_stopwords
    )),
    ('nb', MultinomialNB())
])
pipeline_nb.fit(X_train, y_train)

# Medir tiempo de predicción Naive Bayes
start_nb = time.time()
y_pred_nb = pipeline_nb.predict(X_test)
end_nb = time.time()
nb_pred_time = end_nb - start_nb
nb_pred_time_per_email = nb_pred_time / len(X_test)

# 6. Modelo optimizado: XGBoost
pipeline_xgb = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=4000,
        ngram_range=(1,2),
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
pipeline_xgb.fit(X_train, y_train)

# Medir tiempo de predicción XGBoost
start_xgb = time.time()
y_pred_xgb = pipeline_xgb.predict(X_test)
end_xgb = time.time()
xgb_pred_time = end_xgb - start_xgb
xgb_pred_time_per_email = xgb_pred_time / len(X_test)

# 7. Métricas de desempeño
def get_metrics(y_true, y_pred):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred)
    }

metrics_nb = get_metrics(y_test, y_pred_nb)
metrics_xgb = get_metrics(y_test, y_pred_xgb)

# 8. Mostrar resultados
print("=== Naive Bayes (Tradicional) ===")
print(f"Accuracy:  {metrics_nb['accuracy']:.4f}")
print(f"Precision: {metrics_nb['precision']:.4f}")
print(f"Recall:    {metrics_nb['recall']:.4f}")
print(f"F1-score:  {metrics_nb['f1']:.4f}")
print(f"Tiempo total de predicción: {nb_pred_time:.6f} segundos")
print(f"Tiempo promedio por correo: {nb_pred_time_per_email*1000:.4f} ms")

print("\n=== XGBoost (Optimizado) ===")
print(f"Accuracy:  {metrics_xgb['accuracy']:.4f}")
print(f"Precision: {metrics_xgb['precision']:.4f}")
print(f"Recall:    {metrics_xgb['recall']:.4f}")
print(f"F1-score:  {metrics_xgb['f1']:.4f}")
print(f"Tiempo total de predicción: {xgb_pred_time:.6f} segundos")
print(f"Tiempo promedio por correo: {xgb_pred_time_per_email*1000:.4f} ms")

# 9. Comparación visual de tiempos y precisión
labels = ['Naive Bayes', 'XGBoost']
times = [nb_pred_time_per_email*1000, xgb_pred_time_per_email*1000]
accuracies = [metrics_nb['accuracy'], metrics_xgb['accuracy']]

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.bar(labels, times, color=['skyblue','lightgreen'])
plt.title('Tiempo promedio de predicción por correo')
plt.ylabel('Milisegundos (ms)')

plt.subplot(1,2,2)
plt.bar(labels, accuracies, color=['skyblue','lightgreen'])
plt.title('Precisión (Accuracy)')
plt.ylim(0,1.05)
plt.ylabel('Precisión')

plt.tight_layout()
plt.savefig('comparacion_tiempo_precision.png', dpi=300)
plt.show()

# 10. Predicción de ejemplo y tiempo de respuesta
nuevo_correo = ["¡Gana dinero fácil! Haz clic aquí para reclamar tu premio ahora."]
start_single = time.time()
prediccion = pipeline_xgb.predict(nuevo_correo)
end_single = time.time()
single_pred_time = (end_single - start_single) * 1000  # ms

print(f"\n¿Es sospechoso el nuevo correo?: {'SI' if prediccion[0]==1 else 'NO'}")
print(f"Tiempo de respuesta para un correo nuevo (XGBoost): {single_pred_time:.4f} ms")
