# -*- coding: utf-8 -*-
"""
Modelo NLP Optimizado para Detección de Correos Sospechosos (>90% precisión)
Autor: Postgraduante: MateoDelgado
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import sys

from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, chi2
import warnings

nltk.download('stopwords')

# 1. Carga de datos
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# 2. Normalización de columnas
df.columns = df.columns.str.replace('\n', ' ', regex=True).str.strip()

# 3. Selección de columnas de texto y target (robusto)
col_texto = [c for c in df.columns if 'contenido' in c.lower()][0]
col_target = [c for c in df.columns if 'sospechoso' in c.lower()][0]

# 4. Preprocesamiento avanzado
stemmer = SnowballStemmer('spanish')
stop_words_es = stopwords.words('spanish') + [
    'correo', 'favor', 'gracias', 'adjunto', 'saludos', 'hola', 'estimado',
    'le', 'lo', 'la', 'los', 'las', 'un', 'una', 'de', 'por', 'para'
]

def preprocesamiento_avanzado(texto):
    texto = str(texto).lower()
    texto = re.sub(r'http\S+|www\S+|\S+@\S+', '', texto)
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'[^\w\sáéíóúñü]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    palabras = [stemmer.stem(p) for p in texto.split() if p not in stop_words_es]
    return ' '.join(palabras)

df['texto_procesado'] = df[col_texto].apply(preprocesamiento_avanzado)
df['target'] = df[col_target].astype(str).str.strip().str.lower().map({'si': 1, 'no': 0, 'no esta seguro': 0})

# 5. Filtrar datos válidos
df = df[df['texto_procesado'].str.len() > 10]
df = df[df['target'].isin([0, 1])]

# 6. Verificar cantidad de datos y clases
print(f"\nTotal de ejemplos tras filtrar: {len(df)}")
print("Distribución de clases:\n", df['target'].value_counts())

if len(df) == 0:
    sys.exit("ERROR: No hay datos tras el filtrado. Revisa el nombre de las columnas y el contenido del archivo.")

if df['target'].nunique() < 2:
    sys.exit("ERROR: Solo hay una clase presente tras el filtrado. El modelo requiere ejemplos de ambas clases.")

X = df['texto_procesado']
y = df['target']

# 7. Ajuste dinámico de test_size si hay pocos datos
test_size = 0.2
if len(df) < 20:
    test_size = 0.5
elif len(df) < 100:
    test_size = 0.3

# 8. Split de datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=42
)

print("\nEjemplos en entrenamiento:", len(X_train))
print("Ejemplos en test:", len(X_test))

# 9. Cálculo seguro de scale_pos_weight
n_0 = sum(y_train == 0)
n_1 = sum(y_train == 1)
if n_1 == 0 or n_0 == 0:
    warnings.warn("Una de las clases está ausente en el entrenamiento. scale_pos_weight se fija en 1. Revisa la distribución de clases y el etiquetado.")
    scale_pos_weight = 1
else:
    scale_pos_weight = n_0 / n_1

# 10. Pipeline de procesamiento
pipeline = ImbPipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        min_df=3,
        max_df=0.85,
        sublinear_tf=True
    )),
    ('feature_selector', SelectKBest(chi2, k='all')),  # <- Aquí el cambio clave
    ('smote', SMOTE(sampling_strategy='auto', random_state=42)),
    ('clf', XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        tree_method='hist',
        random_state=42
    ))
])

# 11. Optimización de hiperparámetros
param_grid = {
    'clf__max_depth': [5, 7, 9],
    'clf__learning_rate': [0.01, 0.1, 0.2],
    'clf__subsample': [0.8, 1.0],
    'clf__colsample_bytree': [0.8, 1.0],
    'clf__gamma': [0, 0.1]
}

# 12. Entrenamiento y validación
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    scoring='precision',
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

# 13. Evaluación del mejor modelo
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("\n=== Mejores parámetros ===")
print(grid_search.best_params_)

print("\n=== Reporte de Clasificación Optimizado ===")
print(classification_report(y_test, y_pred, target_names=['No Sospechoso', 'Sospechoso']))

# 14. Matriz de Confusión
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Sospechoso', 'Sospechoso'],
            yticklabels=['No Sospechoso', 'Sospechoso'])
plt.title("Matriz de Confusión - Modelo Optimizado")
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.tight_layout()
plt.show()

# 15. Análisis de características importantes
vectorizer = best_model.named_steps['tfidf']
feature_names = vectorizer.get_feature_names_out()
xgb = best_model.named_steps['clf']
importances = xgb.feature_importances_

# Ajuste para evitar desajustes de dimensiones
if len(importances) > len(feature_names):
    importances = importances[:len(feature_names)]
elif len(importances) < len(feature_names):
    feature_names = feature_names[:len(importances)]

top_features = pd.Series(importances, index=feature_names).sort_values(ascending=False)[:20]
plt.figure(figsize=(12, 8))
top_features.sort_values().plot.barh(color='darkred')
plt.title('Top 20 Características más Importantes')
plt.xlabel('Importancia XGBoost')
plt.tight_layout()
plt.show()
