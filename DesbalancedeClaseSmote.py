# -*- coding: utf-8 -*-
"""
Created on Sun May 18 00:19:52 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

# Descargar stopwords si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 1. Cargar y preparar los datos
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# Unir asunto y contenido del mensaje
df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')

# Columna objetivo binaria
df['sospechoso'] = df['¿Considera este correo sospechoso?'].astype(str).str.strip().str.upper().map({'SI':1, 'NO':0})

# Eliminar filas con valores nulos en variables clave
df = df.dropna(subset=['texto_completo', 'sospechoso'])

X = df['texto_completo']
y = df['sospechoso'].astype(int)

# 2. División de datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# 3. Vectorización de texto
tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1,2),
    stop_words=spanish_stopwords
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4. Visualizar desbalance antes de SMOTE
plt.figure(figsize=(5,3))
sns.countplot(x=y_train)
plt.title('Distribución de clases antes de SMOTE')
plt.xlabel('Clase (0=No sospechoso, 1=Sospechoso)')
plt.ylabel('Cantidad')
plt.tight_layout()
plt.show()

print("Distribución antes de SMOTE:\n", pd.Series(y_train).value_counts())

# 5. Aplicar SMOTE
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_tfidf, y_train)

# 6. Visualizar desbalance después de SMOTE
plt.figure(figsize=(5,3))
sns.countplot(x=y_train_bal)
plt.title('Distribución de clases después de SMOTE')
plt.xlabel('Clase (0=No sospechoso, 1=Sospechoso)')
plt.ylabel('Cantidad')
plt.tight_layout()
plt.show()

print("Distribución después de SMOTE:\n", pd.Series(y_train_bal).value_counts())

# 7. Entrenamiento y evaluación con Random Forest (puedes cambiar el modelo)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_bal, y_train_bal)
y_pred = clf.predict(X_test_tfidf)

print("\n=== MATRIZ DE CONFUSIÓN ===")
print(confusion_matrix(y_test, y_pred))
print("\n=== REPORTE DE CLASIFICACIÓN ===")
print(classification_report(y_test, y_pred, digits=4))

# 8. Métricas principales
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# 9. Gráfica de matriz de confusión
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay.from_estimator(clf, X_test_tfidf, y_test, display_labels=["No sospechoso", "Sospechoso"], cmap='Blues')
plt.title("Matriz de confusión - Random Forest (SMOTE)")
plt.tight_layout()
plt.show()
