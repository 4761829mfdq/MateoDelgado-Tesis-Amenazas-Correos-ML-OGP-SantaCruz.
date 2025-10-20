# -*- coding: utf-8 -*-
"""
Created on Sat May 17 19:29:55 2025

@author: Mateo
"""

# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 05:22:25 2025

@author: :====Postgraduante: Mateo Delgado====:
"""

# =========================
# 1. Importar librerías
# =========================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

# Para el gráfico
import seaborn as sns
import matplotlib.pyplot as plt

# =========================
# 2. Cargar el dataset
# =========================
df = pd.read_csv('Formulario_respuestas_1500_correosOGP_rectificado_finalCSV.csv')

# =========================
# 3. Preprocesamiento
# =========================
df['texto_completo'] = df['Asunto del correo recibido'].fillna('') + ' ' + df['Contenido del mensaje'].fillna('')

df['sospechoso'] = df['¿Considera este correo sospechoso?'].str.strip().str.upper().map({'SI':1, 'NO':0})

df = df.dropna(subset=['texto_completo', 'sospechoso'])

# =========================
# 4. División de datos
# =========================
X = df['texto_completo']
y = df['sospechoso']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 5. Obtener stopwords en español
# =========================
spanish_stopwords = stopwords.words('spanish')

# =========================
# 6. Pipeline de ML
# =========================
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=3000,
        ngram_range=(1,2),
        stop_words=spanish_stopwords
    )),
    ('xgb', XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    ))
])

# =========================
# 7. Entrenamiento
# =========================
pipeline.fit(X_train, y_train)

# =========================
# 8. Evaluación
# =========================
y_pred = pipeline.predict(X_test)

print("=== Matriz de confusión ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Reporte de Clasificación ===")
print(classification_report(y_test, y_pred, digits=4))

print("\n=== Métricas principales ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

# =========================
# 8b. Gráfico vistoso de la matriz de confusión
# =========================
cm = confusion_matrix(y_test, y_pred)
labels = ['No Sospechoso', 'Sospechoso']

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels, cbar=False)
plt.xlabel('Predicción')
plt.ylabel('Valor real')
plt.title('Matriz de Confusión - Clasificación de Correos Sospechosos')
plt.show()

# =========================
# 9. Uso del modelo (ejemplo)
# =========================
nuevo_correo = ["¡Gana dinero fácil! Haz clic aquí para reclamar tu premio ahora."]
prediccion = pipeline.predict(nuevo_correo)
print("\n¿Es sospechoso el nuevo correo?:", "SI" if prediccion[0] == 1 else "NO")
