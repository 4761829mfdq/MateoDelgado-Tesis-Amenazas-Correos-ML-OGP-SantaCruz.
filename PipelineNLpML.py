# -*- coding: utf-8 -*-
"""
Created on Sun May 18 00:15:49 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

# Descargar stopwords en español si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 1. Cargar y preparar los datos
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# Unir asunto y contenido del mensaje
df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')

# Convertir columna objetivo a binaria
df['sospechoso'] = df['¿Considera este correo sospechoso?'].astype(str).str.strip().str.upper().map({'SI':1, 'NO':0})

# Eliminar filas con valores nulos en variables clave
df = df.dropna(subset=['texto_completo', 'sospechoso'])

X = df['texto_completo']
y = df['sospechoso'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# 2. Definir modelos y pipelines
modelos = {
    'SVM': SVC(kernel='linear', probability=True, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42),
    'Naive Bayes': MultinomialNB()
}

pipelines = {
    nombre: Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=3000,
            ngram_range=(1,2),
            stop_words=spanish_stopwords
        )),
        ('clf', modelo)
    ])
    for nombre, modelo in modelos.items()
}

# 3. Entrenamiento y evaluación
resultados = []

for nombre, pipeline in pipelines.items():
    print(f"\nEntrenando y evaluando: {nombre}")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    # Para ROC-AUC, obtener probabilidades si es posible
    if hasattr(pipeline.named_steps['clf'], "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:,1]
    else:
        # SVM sin probabilidad: usar decision_function y escalar a [0,1]
        y_decision = pipeline.decision_function(X_test)
        y_proba = (y_decision - y_decision.min()) / (y_decision.ptp() + 1e-8)
    resultados.append({
        'Modelo': nombre,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba)
    })

# 4. Mostrar tabla de métricas
tabla = pd.DataFrame(resultados)
print("\n=== TABLA DE MÉTRICAS POR MODELO ===")
print(tabla.round(4).to_string(index=False))

# 5. Gráfica comparativa de métricas
plt.figure(figsize=(10,6))
metricas = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
tabla_plot = tabla.set_index("Modelo")[metricas]
tabla_plot.plot(kind="bar", figsize=(10,6), ylim=(0,1), colormap="Set2")
plt.title("Comparación de Métricas: SVM, Random Forest, XGBoost, Naive Bayes")
plt.ylabel("Valor")
plt.xlabel("Modelo")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
