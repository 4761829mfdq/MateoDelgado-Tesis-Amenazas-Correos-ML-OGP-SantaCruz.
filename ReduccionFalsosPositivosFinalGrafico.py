# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 05:22:25 2025

@author: :====Postgraduante: Mateo Delgado====:
"""

# 1. Importar librerías
import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Descargar stopwords si es necesario
nltk.download('stopwords')
from nltk.corpus import stopwords

# 2. Cargar el dataset
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# 3. Preprocesamiento de texto
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r'\d+', ' ', texto)
    texto = re.sub(r'[^\w\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto)
    return texto.strip()

df['texto_completo'] = (df['Asunto del correo recibido'].fillna('') + ' ' +
                        df['Contenido del mensaje'].fillna('')).apply(limpiar_texto)
df['sospechoso'] = df['¿Considera este correo sospechoso?'].str.strip().str.upper().map({'SI':1, 'NO':0})
df = df.dropna(subset=['texto_completo', 'sospechoso'])

# 4. División de datos
X = df['texto_completo']
y = df['sospechoso']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# 5. Modelo tradicional: Naive Bayes
pipeline_nb = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=2000,
        ngram_range=(1,2),
        stop_words=spanish_stopwords
    )),
    ('nb', MultinomialNB())
])
pipeline_nb.fit(X_train, y_train)
y_pred_nb = pipeline_nb.predict(X_test)
cm_nb = confusion_matrix(y_test, y_pred_nb)
fp_nb = cm_nb[0,1]  # Falsos positivos
fn_nb = cm_nb[1,0]  # Falsos negativos
tn_nb = cm_nb[0,0]
tp_nb = cm_nb[1,1]
fp_rate_nb = fp_nb / (fp_nb + tn_nb)
precision_nb = precision_score(y_test, y_pred_nb)
recall_nb = recall_score(y_test, y_pred_nb)
f1_nb = f1_score(y_test, y_pred_nb)
accuracy_nb = accuracy_score(y_test, y_pred_nb)

print("\n=== Naive Bayes (Tradicional) ===")
print("Matriz de confusión:")
print(cm_nb)
print(classification_report(y_test, y_pred_nb, digits=4))
print(f"Tasa de falsos positivos (FP rate): {fp_rate_nb:.4f}")

# 6. Modelo optimizado: XGBoost
pipeline_xgb = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=4000,
        ngram_range=(1,2),
        stop_words=spanish_stopwords
    )),
    ('xgb', XGBClassifier(
        n_estimators=350,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    ))
])
pipeline_xgb.fit(X_train, y_train)
y_pred_xgb = pipeline_xgb.predict(X_test)
cm_xgb = confusion_matrix(y_test, y_pred_xgb)
fp_xgb = cm_xgb[0,1]
fn_xgb = cm_xgb[1,0]
tn_xgb = cm_xgb[0,0]
tp_xgb = cm_xgb[1,1]
fp_rate_xgb = fp_xgb / (fp_xgb + tn_xgb)
precision_xgb = precision_score(y_test, y_pred_xgb)
recall_xgb = recall_score(y_test, y_pred_xgb)
f1_xgb = f1_score(y_test, y_pred_xgb)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)

print("\n=== XGBoost (Optimizado) ===")
print("Matriz de confusión:")
print(cm_xgb)
print(classification_report(y_test, y_pred_xgb, digits=4))
print(f"Tasa de falsos positivos (FP rate): {fp_rate_xgb:.4f}")

# 7. Comparación y mejora
if fp_rate_nb > 0:
    improvement = (fp_rate_nb - fp_rate_xgb) / fp_rate_nb * 100
else:
    improvement = 0.0

print(f"\nReducción relativa de falsos positivos: {improvement:.2f}%")
print(f"¿Se cumple el objetivo de reducir FP al menos 30%?: {'SI' if improvement >= 30 else 'NO'}")
print(f"Precisión global del modelo XGBoost: {accuracy_xgb:.4f}")

# 8. Predicción de ejemplo
nuevo_correo = ["¡Gana dinero fácil! Haz clic aquí para reclamar tu premio ahora."]
prediccion = pipeline_xgb.predict(nuevo_correo)
print("\n¿Es sospechoso el nuevo correo?:", "SI" if prediccion[0] == 1 else "NO")

# 9. GRAFICAS PARA LA TESIS

# Matriz de confusión Naive Bayes
plt.figure(figsize=(6,5))
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Matriz de Confusión - Naive Bayes')
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.savefig('matriz_confusion_naivebayes.png', dpi=300)
plt.show()

# Matriz de confusión XGBoost
plt.figure(figsize=(6,5))
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Greens', cbar=False)
plt.title('Matriz de Confusión - XGBoost')
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.savefig('matriz_confusion_xgboost.png', dpi=300)
plt.show()

# Comparación de tasas de falsos positivos
plt.figure(figsize=(7,5))
modelos = ['Naive Bayes', 'XGBoost']
fp_rates = [fp_rate_nb, fp_rate_xgb]
sns.barplot(x=modelos, y=fp_rates, palette='Set2')
plt.title('Comparación de Tasa de Falsos Positivos')
plt.ylabel('Tasa de Falsos Positivos')
plt.ylim(0, max(fp_rates)*1.2 if max(fp_rates)>0 else 0.1)
plt.savefig('comparacion_fp_rate.png', dpi=300)
plt.show()

# Comparación de precisión, recall y F1-score
plt.figure(figsize=(8,5))
metricas = ['Precisión', 'Recall', 'F1-score']
nb_scores = [precision_nb, recall_nb, f1_nb]
xgb_scores = [precision_xgb, recall_xgb, f1_xgb]
x = range(len(metricas))
plt.bar([i - 0.15 for i in x], nb_scores, width=0.3, label='Naive Bayes', color='skyblue')
plt.bar([i + 0.15 for i in x], xgb_scores, width=0.3, label='XGBoost', color='lightgreen')
plt.xticks(x, metricas)
plt.ylim(0, 1.05)
plt.ylabel('Valor')
plt.title('Comparación de Métricas de Desempeño')
plt.legend()
plt.savefig('comparacion_metricas.png', dpi=300)
plt.show()
