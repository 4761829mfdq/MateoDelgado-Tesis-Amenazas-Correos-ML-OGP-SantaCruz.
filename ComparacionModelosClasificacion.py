# -*- coding: utf-8 -*-
"""
Created on Sat May 17 19:43:51 2025

@author: Mateo
"""

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

# =========================
# 1. Cargar y preparar los datos
# =========================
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
        n_estimators=200, learning_rate=0.1, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric='logloss', random_state=42
    ),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42)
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
metricas = {'Modelo': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'AUC': []}
roc_curves = {}

for nombre, pipeline in pipelines.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:,1]
    # Guardar métricas
    metricas['Modelo'].append(nombre)
    metricas['Accuracy'].append(accuracy_score(y_test, y_pred))
    metricas['Precision'].append(precision_score(y_test, y_pred))
    metricas['Recall'].append(recall_score(y_test, y_pred))
    metricas['F1'].append(f1_score(y_test, y_pred))
    metricas['AUC'].append(roc_auc_score(y_test, y_proba))
    # Guardar curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_curves[nombre] = (fpr, tpr)

# =========================
# 4. Gráfico comparativo de métricas
# =========================
df_metricas = pd.DataFrame(metricas).set_index('Modelo')
plt.figure(figsize=(10,6))
df_metricas.plot(kind='bar', figsize=(12,7), colormap='Set2')
plt.title('Comparativo de métricas de modelos')
plt.ylabel('Valor')
plt.ylim(0,1.05)
plt.legend(loc='lower right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# =========================
# 5. Gráfico comparativo de curvas ROC
# =========================
plt.figure(figsize=(8,7))
for nombre, (fpr, tpr) in roc_curves.items():
    auc_score = df_metricas.loc[nombre, 'AUC']
    plt.plot(fpr, tpr, lw=2, label=f'{nombre} (AUC={auc_score:.3f})')
plt.plot([0,1], [0,1], color='gray', linestyle='--')
plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
plt.title('Curvas ROC comparativas')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()
