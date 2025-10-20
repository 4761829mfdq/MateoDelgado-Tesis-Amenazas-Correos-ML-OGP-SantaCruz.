# -*- coding: utf-8 -*-
"""
Created on Sun May 18 00:31:55 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

# Descargar stopwords si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 1. Cargar y preparar los datos
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')
df['sospechoso'] = df['¿Considera este correo sospechoso?'].astype(str).str.strip().str.upper().map({'SI':1, 'NO':0})
df = df.dropna(subset=['texto_completo', 'sospechoso'])

X = df['texto_completo']
y = df['sospechoso'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# 2. Vectorización y modelo
tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1,2),
    stop_words=spanish_stopwords
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Puedes cambiar el modelo aquí:
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train_tfidf, y_train)
y_pred = modelo.predict(X_test_tfidf)
y_proba = modelo.predict_proba(X_test_tfidf)[:,1]

# 3. Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("\n=== MATRIZ DE CONFUSIÓN ===")
print(cm)
ConfusionMatrixDisplay(cm, display_labels=["No sospechoso", "Sospechoso"]).plot(cmap='Blues')
plt.title("Matriz de Confusión")
plt.tight_layout()
plt.show()

# 4. ROC-AUC y curva ROC
roc_auc = roc_auc_score(y_test, y_proba)
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
print(f"\nROC-AUC: {roc_auc:.4f}")

plt.figure(figsize=(7,6))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.3f})', color='navy')
plt.plot([0,1], [0,1], 'k--', lw=1)
plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
plt.title('Curva ROC')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 5. Otras métricas principales
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"\n=== MÉTRICAS PRINCIPALES ===")
print(f"Accuracy :  {accuracy:.4f}")
print(f"Precision:  {precision:.4f}")
print(f"Recall   :  {recall:.4f}")
print(f"F1-score :  {f1:.4f}")

# 6. (Opcional) Reporte de clasificación completo
from sklearn.metrics import classification_report
print("\n=== REPORTE DE CLASIFICACIÓN ===")
print(classification_report(y_test, y_pred, digits=4, target_names=["No sospechoso", "Sospechoso"]))
