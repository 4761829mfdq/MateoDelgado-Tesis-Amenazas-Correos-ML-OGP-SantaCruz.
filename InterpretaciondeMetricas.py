# -*- coding: utf-8 -*-
"""
Created on Sat May 17 21:18:54 2025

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
# 3. Entrenamiento, predicción y métricas
# =========================
resultados = []

for nombre, pipeline in pipelines.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:,1]
    resultados.append({
        'Modelo': nombre,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba)
    })

tabla_metricas = pd.DataFrame(resultados)
print("\n=== TABLA DE MÉTRICAS POR MODELO ===")
print(tabla_metricas.round(4).to_string(index=False))

# =========================
# 4. Interpretación automática de métricas
# =========================
def interpretar_metrica(nombre, valor):
    if valor >= 0.9:
        return f"Excelente {nombre.lower()} ({valor:.2f}): el modelo es muy confiable en este aspecto."
    elif valor >= 0.8:
        return f"Buen {nombre.lower()} ({valor:.2f}): el modelo tiene un desempeño sólido."
    elif valor >= 0.7:
        return f"{nombre} aceptable ({valor:.2f}): el modelo puede mejorar, pero es útil."
    else:
        return f"{nombre} bajo ({valor:.2f}): el modelo requiere mejoras para producción."

print("\n=== INTERPRETACIÓN DE MÉTRICAS POR MODELO ===\n")
for idx, fila in tabla_metricas.iterrows():
    print(f"--- {fila['Modelo']} ---")
    print(interpretar_metrica("Accuracy", fila['Accuracy']))
    print(interpretar_metrica("Precisión", fila['Precision']))
    print(interpretar_metrica("Recall", fila['Recall']))
    print(interpretar_metrica("F1-score", fila['F1-score']))
    print(interpretar_metrica("AUC", fila['AUC']))
    print()

# =========================
# 5. Explicación de cada métrica (texto fijo para informe)
# =========================
print("=== SIGNIFICADO DE LAS MÉTRICAS ===")
print("""
- Accuracy: Proporción de correos correctamente clasificados (sospechosos y no sospechosos).
- Precisión: De todos los correos que el modelo marcó como sospechosos, ¿cuántos realmente lo eran?
- Recall (Sensibilidad): De todos los correos realmente sospechosos, ¿cuántos detectó el modelo?
- F1-score: Equilibrio entre precisión y recall. Útil cuando hay clases desbalanceadas.
- AUC: Capacidad del modelo para distinguir entre correos sospechosos y no sospechosos en todos los umbrales posibles. Un AUC cercano a 1 indica excelente discriminación.
""")
