# -*- coding: utf-8 -*-
"""
Created on Sat May 17 20:07:31 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

# ================
# 1. Cargar y preparar los datos
# ================
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# Unir asunto y contenido
df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')

# Columna objetivo binaria
df['sospechoso'] = df['¿Considera este correo sospechoso?'].str.strip().str.upper().map({'SI':1, 'NO':0})

# Eliminar filas nulas en variables clave
df = df.dropna(subset=['texto_completo', 'sospechoso'])

X = df['texto_completo']
y = df['sospechoso']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# =========================
# 2. Definir modelos y pipelines
# =========================
modelos = {
    'XGBoost': XGBClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric='logloss', random_state=42
    ),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=150, random_state=42)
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

# =========================
# 3. Entrenamiento, predicción y medición de tiempos
# =========================
resultados = []

for nombre, pipeline in pipelines.items():
    # Medir tiempo de entrenamiento
    start_train = time.time()
    pipeline.fit(X_train, y_train)
    end_train = time.time()
    tiempo_entrenamiento = end_train - start_train

    # Medir tiempo de predicción
    start_pred = time.time()
    y_pred = pipeline.predict(X_test)
    end_pred = time.time()
    tiempo_prediccion = end_pred - start_pred

    y_proba = pipeline.predict_proba(X_test)[:,1]
    resultados.append({
        'Modelo': nombre,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba),
        'Tiempo Entrenamiento (s)': tiempo_entrenamiento,
        'Tiempo Predicción (s)': tiempo_prediccion
    })

# =========================
# 4. Mostrar tabla de métricas y tiempos
# =========================
tabla_tiempos = pd.DataFrame(resultados)
print("\n=== TABLA DE MÉTRICAS Y TIEMPOS POR MODELO ===")
print(tabla_tiempos.round(4).to_string(index=False))

# =========================
# 5. Gráficas comparativas
# =========================

# --- Gráfico de tiempos ---
plt.figure(figsize=(10,5))
sns.barplot(data=tabla_tiempos.melt(id_vars='Modelo', value_vars=['Tiempo Entrenamiento (s)', 'Tiempo Predicción (s)']),
            x='Modelo', y='value', hue='variable', palette='Set2')
plt.title('Comparación de Tiempos de Entrenamiento y Predicción')
plt.ylabel('Segundos')
plt.xlabel('Modelo')
plt.legend(title='Tipo de Tiempo')
plt.tight_layout()
plt.show()

# --- Gráfico de métricas ---
plt.figure(figsize=(12,6))
sns.barplot(data=tabla_tiempos.melt(id_vars='Modelo', value_vars=['Accuracy','Precision','Recall','F1-score','AUC']),
            x='Modelo', y='value', hue='variable', palette='Set1')
plt.title('Comparación de Métricas por Modelo')
plt.ylabel('Valor')
plt.xlabel('Modelo')
plt.ylim(0,1.05)
plt.legend(title='Métrica')
plt.tight_layout()
plt.show()
