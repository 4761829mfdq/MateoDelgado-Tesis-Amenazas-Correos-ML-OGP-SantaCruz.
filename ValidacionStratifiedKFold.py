# -*- coding: utf-8 -*-
"""
Created on Sun May 18 00:26:32 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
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

# Descargar stopwords si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 1. Cargar y preparar los datos
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')
df['sospechoso'] = df['¿Considera este correo sospechoso?'].astype(str).str.strip().str.upper().map({'SI':1, 'NO':0})
df = df.dropna(subset=['texto_completo', 'sospechoso'])

X = df['texto_completo'].values
y = df['sospechoso'].astype(int).values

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

# 3. Validación cruzada estratificada
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultados = []

for nombre, pipeline in pipelines.items():
    print(f"\nValidando modelo: {nombre}")
    accs, precs, recs, f1s, aucs = [], [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        # Para ROC-AUC, obtener probabilidades si es posible
        if hasattr(pipeline.named_steps['clf'], "predict_proba"):
            y_proba_all = pipeline.predict_proba(X_test)
            # Asegurarse de que hay dos columnas (clases)
            if y_proba_all.shape[1] == 2:
                y_proba = y_proba_all[:,1]
            else:
                # Si solo hay una columna, usar esa (caso extremo, pero no debería ocurrir en binario)
                y_proba = y_proba_all[:,0]
        else:
            # SVM sin probabilidad: usar decision_function y escalar a [0,1]
            y_decision = pipeline.decision_function(X_test)
            y_proba = (y_decision - y_decision.min()) / (y_decision.ptp() + 1e-8)
        accs.append(accuracy_score(y_test, y_pred))
        precs.append(precision_score(y_test, y_pred, zero_division=0))
        recs.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))
        try:
            aucs.append(roc_auc_score(y_test, y_proba))
        except ValueError:
            aucs.append(np.nan)
        print(f"  Fold {fold}: F1={f1s[-1]:.4f}, AUC={aucs[-1]:.4f}")
    resultados.append({
        'Modelo': nombre,
        'Accuracy': np.mean(accs),
        'Precision': np.mean(precs),
        'Recall': np.mean(recs),
        'F1-score': np.mean(f1s),
        'AUC': np.nanmean(aucs),
        'Std F1': np.std(f1s),
        'Std AUC': np.nanstd(aucs)
    })

# 4. Mostrar tabla de métricas promedio y desviación estándar
tabla = pd.DataFrame(resultados)
print("\n=== TABLA DE MÉTRICAS PROMEDIO (Stratified K-Fold) ===")
print(tabla[['Modelo','Accuracy','Precision','Recall','F1-score','AUC','Std F1','Std AUC']].round(4).to_string(index=False))

# 5. Gráfica comparativa de métricas promedio
plt.figure(figsize=(10,6))
metricas = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
tabla_plot = tabla.set_index("Modelo")[metricas]
tabla_plot.plot(kind="bar", figsize=(10,6), ylim=(0,1), colormap="Set2")
plt.title("Validación cruzada Stratified K-Fold (Promedio de Métricas)")
plt.ylabel("Valor")
plt.xlabel("Modelo")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
