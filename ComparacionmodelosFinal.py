# -*- coding: utf-8 -*-
"""
Created on Sun May 18 01:03:14 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import nltk

# SUPRIMIR WARNINGS DE TRANSFORMERS Y OTROS
import warnings
from transformers import logging as hf_logging
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

import torch
from transformers import AutoTokenizer, AutoModel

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

# 2. Split y vectorización
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
spanish_stopwords = stopwords.words('spanish')
tfidf = TfidfVectorizer(
    max_features=2000,
    ngram_range=(1,2),
    stop_words=spanish_stopwords
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 3. SMOTE para balancear clases en entrenamiento
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_tfidf, y_train)

# 4. Modelos clásicos con pipeline y GridSearchCV + StratifiedKFold
modelos = {
    'SVM': SVC(kernel='linear', probability=True, random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'XGBoost': XGBClassifier(eval_metric='logloss', random_state=42),
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}
param_grids = {
    'SVM': {'clf__C': [1]},
    'Random Forest': {'clf__n_estimators': [100], 'clf__max_depth': [None]},
    'XGBoost': {'clf__n_estimators': [100], 'clf__max_depth': [5]},
    'Naive Bayes': {'clf__alpha': [1.0]},
    'Logistic Regression': {'clf__C': [1]}
}

resultados = []
mejor_reportes = {}

for nombre, modelo in modelos.items():
    print(f"\nOptimizando y validando: {nombre}")
    pipeline = Pipeline([
        ('clf', modelo)
    ])
    grid = GridSearchCV(
        pipeline,
        param_grids[nombre],
        scoring='f1',
        n_jobs=-1,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        verbose=0
    )
    grid.fit(X_train_bal, y_train_bal)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test_tfidf)
    if hasattr(best_model.named_steps['clf'], "predict_proba"):
        y_proba = best_model.predict_proba(X_test_tfidf)[:,1]
    else:
        y_decision = best_model.decision_function(X_test_tfidf)
        y_proba = (y_decision - y_decision.min()) / (y_decision.ptp() + 1e-8)
    resultados.append({
        'Modelo': nombre,
        'F1-score': f1_score(y_test, y_pred, zero_division=0),
        'AUC': roc_auc_score(y_test, y_proba),
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0)
    })
    mejor_reportes[nombre] = {
        'y_pred': y_pred,
        'y_proba': y_proba,
        'classification_report': classification_report(y_test, y_pred, digits=4, target_names=["No sospechoso", "Sospechoso"]),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

# 5. DistilBERT y BETO: embeddings + Logistic Regression (rápido y justo)
def get_embeddings(model_name, texts, batch_size=64, max_length=96):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
            outputs = model(**encoded)
            batch_emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
            embeddings.append(batch_emb)
    return np.vstack(embeddings)

for nombre, modelo_hf in {
    "DistilBERT": "distilbert-base-multilingual-cased",
    "BETO": "dccuchile/bert-base-spanish-wwm-cased"
}.items():
    print(f"\nExtrayendo embeddings y entrenando LR: {nombre}")
    X_train_emb = get_embeddings(modelo_hf, list(X_train)[:300])
    X_test_emb = get_embeddings(modelo_hf, list(X_test)[:100])
    y_train_small = y_train.iloc[:300]
    y_test_small = y_test.iloc[:100]
    X_train_emb_bal, y_train_emb_bal = smote.fit_resample(X_train_emb, y_train_small)
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X_train_emb_bal, y_train_emb_bal)
    y_pred = clf.predict(X_test_emb)
    y_proba = clf.predict_proba(X_test_emb)[:,1]
    resultados.append({
        'Modelo': nombre,
        'F1-score': f1_score(y_test_small, y_pred, zero_division=0),
        'AUC': roc_auc_score(y_test_small, y_proba),
        'Accuracy': accuracy_score(y_test_small, y_pred),
        'Precision': precision_score(y_test_small, y_pred, zero_division=0),
        'Recall': recall_score(y_test_small, y_pred, zero_division=0)
    })
    mejor_reportes[nombre] = {
        'y_pred': y_pred,
        'y_proba': y_proba,
        'classification_report': classification_report(y_test_small, y_pred, digits=4, target_names=["No sospechoso", "Sospechoso"]),
        'confusion_matrix': confusion_matrix(y_test_small, y_pred)
    }

# 6. Tabla comparativa de métricas
tabla = pd.DataFrame(resultados)
tabla = tabla.sort_values('F1-score', ascending=False)
print("\n=== TABLA DE MÉTRICAS FINAL POR MODELO ===")
print(tabla.round(4).to_string(index=False))

# 7. Gráfica comparativa de F1-score y AUC
plt.figure(figsize=(10,6))
tabla_plot = tabla.set_index("Modelo")[["F1-score", "AUC"]]
tabla_plot.plot(kind="bar", figsize=(10,6), ylim=(0,1), colormap="Set2")
plt.title("Comparación de Modelos: F1-score y ROC-AUC")
plt.ylabel("Valor")
plt.xlabel("Modelo")
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# 8. Reporte detallado, matriz de confusión y curva ROC del mejor modelo
mejor_idx = tabla['F1-score'].idxmax()
mejor_modelo = tabla.loc[mejor_idx, 'Modelo']
print(f"\n=== MEJOR MODELO SEGÚN F1-score: {mejor_modelo} ===")
print(mejor_reportes[mejor_modelo]['classification_report'])

cm = mejor_reportes[mejor_modelo]['confusion_matrix']
ConfusionMatrixDisplay(cm, display_labels=["No sospechoso", "Sospechoso"]).plot(cmap='Blues')
plt.title(f"Matriz de Confusión - {mejor_modelo}")
plt.tight_layout()
plt.show()

fpr, tpr, thresholds = roc_curve(
    y_test_small if mejor_modelo in ["DistilBERT", "BETO"] else y_test,
    mejor_reportes[mejor_modelo]['y_proba']
)
roc_auc = tabla.loc[mejor_idx, 'AUC']
plt.figure(figsize=(7,6))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.3f})', color='navy')
plt.plot([0,1], [0,1], 'k--', lw=1)
plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
plt.title(f'Curva ROC - {mejor_modelo}')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
