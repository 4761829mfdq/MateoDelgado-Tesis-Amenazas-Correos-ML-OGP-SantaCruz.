# -*- coding: utf-8 -*-
"""
Created on Sun May 18 00:22:55 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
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

# 2. Definir el pipeline y el espacio de hiperparámetros
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        stop_words=spanish_stopwords,
        max_features=3000,
        ngram_range=(1,2)
    )),
    ('clf', RandomForestClassifier(random_state=42))
])

param_grid = {
    'clf': [
        RandomForestClassifier(random_state=42),
        XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        SVC(kernel='linear', probability=True, random_state=42),
        MultinomialNB()
    ],
    'clf__n_estimators': [100, 200],  # Solo para RandomForest y XGBoost
    'clf__max_depth': [None, 10, 20], # Solo para RandomForest y XGBoost
    'clf__C': [0.5, 1, 2],            # Solo para SVC
    'clf__alpha': [0.1, 1.0],         # Solo para MultinomialNB
}

# Para evitar errores, creamos grids específicos para cada modelo:
search_spaces = [
    {
        'clf': [RandomForestClassifier(random_state=42)],
        'clf__n_estimators': [100, 200],
        'clf__max_depth': [None, 10, 20]
    },
    {
        'clf': [XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)],
        'clf__n_estimators': [100, 200],
        'clf__max_depth': [3, 5, 10]
    },
    {
        'clf': [SVC(kernel='linear', probability=True, random_state=42)],
        'clf__C': [0.5, 1, 2]
    },
    {
        'clf': [MultinomialNB()],
        'clf__alpha': [0.1, 1.0]
    }
]

# 3. Ejecutar GridSearchCV para cada modelo
mejores_resultados = []

for param_grid in search_spaces:
    grid = GridSearchCV(
        pipeline,
        param_grid,
        scoring='f1',
        n_jobs=-1,
        cv=3,
        verbose=2
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    if hasattr(best_model.named_steps['clf'], "predict_proba"):
        y_proba = best_model.predict_proba(X_test)[:,1]
    else:
        y_decision = best_model.decision_function(X_test)
        y_proba = (y_decision - y_decision.min()) / (y_decision.ptp() + 1e-8)
    mejores_resultados.append({
        'Modelo': type(best_model.named_steps['clf']).__name__,
        'Mejores Hiperparámetros': grid.best_params_,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba)
    })
    print(f"\n=== Mejor modelo: {type(best_model.named_steps['clf']).__name__} ===")
    print("Mejores hiperparámetros:", grid.best_params_)
    print(classification_report(y_test, y_pred, digits=4))

# 4. Mostrar tabla de mejores resultados
tabla = pd.DataFrame(mejores_resultados)
print("\n=== TABLA DE MEJORES MODELOS Y MÉTRICAS ===")
print(tabla[['Modelo','Mejores Hiperparámetros','Accuracy','Precision','Recall','F1-score','AUC']].round(4).to_string(index=False))

# 5. Gráfica comparativa de métricas
plt.figure(figsize=(10,6))
metricas = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
tabla_plot = tabla.set_index("Modelo")[metricas]
tabla_plot.plot(kind="bar", figsize=(10,6), ylim=(0,1), colormap="Set2")
plt.title("Comparación de Métricas (Mejores Modelos Optimización GridSearchCV)")
plt.ylabel("Valor")
plt.xlabel("Modelo")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
