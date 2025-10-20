# -*- coding: utf-8 -*-
"""
Created on Sat May 17 23:35:38 2025

@author: Mateo
"""

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Configuración general
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

# 2. Cargar y preparar los datos
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')
df['sospechoso'] = df['¿Considera este correo sospechoso?'].astype(str).str.strip().str.upper().map({'SI':1, 'NO':0})
df = df.dropna(subset=['texto_completo', 'sospechoso'])

X = df['texto_completo'].tolist()
y = df['sospechoso'].astype(int).tolist()

# ⚠️ Para pruebas rápidas, puedes reducir el tamaño del set (quítalo para ejecución final)
X = X[:300]
y = y[:300]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Función optimizada para obtener embeddings
def get_embeddings(model_name, texts, tokenizer=None, model=None, batch_size=16, max_length=64):
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    if model is None:
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()

    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors='pt').to(device)
            outputs = model(**encoded)
            batch_emb = outputs.last_hidden_state.mean(dim=1).detach().cpu().numpy()
            embeddings.append(batch_emb)
    return np.vstack(embeddings)

# 4. Comparar modelos BETO y DistilBERT
modelos = {
    "DistilBERT Multilingüe": "distilbert-base-multilingual-cased",
    "BETO (Spanish)": "dccuchile/bert-base-spanish-wwm-cased"
}

resultados = []

for nombre, modelo_name in modelos.items():
    print(f"\n[+] Procesando con: {nombre}")
    
    tokenizer = AutoTokenizer.from_pretrained(modelo_name)
    model = AutoModel.from_pretrained(modelo_name).to(device).eval()

    # Archivos de cache (opcional para evitar recomputar)
    path_train = f"{nombre.replace(' ', '_')}_train.npy"
    path_test = f"{nombre.replace(' ', '_')}_test.npy"

    if os.path.exists(path_train) and os.path.exists(path_test):
        X_train_emb = np.load(path_train)
        X_test_emb = np.load(path_test)
        print("Embeddings cargados desde archivos .npy")
    else:
        X_train_emb = get_embeddings(modelo_name, X_train, tokenizer, model)
        X_test_emb  = get_embeddings(modelo_name, X_test, tokenizer, model)
        np.save(path_train, X_train_emb)
        np.save(path_test, X_test_emb)

    print("Entrenando modelo Logistic Regression...")
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_emb, y_train)
    y_pred = clf.predict(X_test_emb)
    y_proba = clf.predict_proba(X_test_emb)[:, 1]

    resultados.append({
        "Modelo": nombre,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba)
    })

# 5. Mostrar tabla de métricas
tabla = pd.DataFrame(resultados)
print("\n=== TABLA DE MÉTRICAS POR MODELO ===")
print(tabla.round(4).to_string(index=False))

# 6. Gráfica comparativa
plt.figure(figsize=(10,6))
metricas = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
tabla_plot = tabla.set_index("Modelo")[metricas]
tabla_plot.plot(kind="bar", figsize=(10,6), ylim=(0,1), colormap="Set2")
plt.title("Comparación de Métricas: DistilBERT vs BETO (Embeddings + LR)")
plt.ylabel("Valor")
plt.xlabel("Modelo")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
