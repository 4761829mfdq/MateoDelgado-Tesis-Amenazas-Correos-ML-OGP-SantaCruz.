# -*- coding: utf-8 -*-
"""
Created on Sat May 17 19:49:36 2025

@author: Mateo
"""

import pandas as pd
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
# 1. Cargar datos
# ================
# Cambia la ruta si es necesario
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
# 3. Entrenamiento y evaluación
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

# =========================
# 4. Mostrar tabla de métricas
# =========================
tabla_metricas = pd.DataFrame(resultados)
print("\n=== TABLA DE MÉTRICAS POR MODELO ===")
print(tabla_metricas.round(4).to_string(index=False))
