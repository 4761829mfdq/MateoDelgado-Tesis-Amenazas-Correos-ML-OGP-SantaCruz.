# -*- coding: utf-8 -*-
"""
Created on Thu May 15 23:31:04 2025

@author: Mateo
"""

# 1. Importar librerías
import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import time
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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

df['texto_completo'] = (
    df['Asunto del correo recibido'].fillna('') + ' ' +
    df['Contenido del mensaje'].fillna('')
).apply(limpiar_texto)
df['sospechoso'] = df['¿Considera este correo sospechoso?'].str.strip().str.upper().map({'SI':1, 'NO':0})
df = df.dropna(subset=['texto_completo', 'sospechoso'])

# 4. División de datos
X = df['texto_completo']
y = df['sospechoso']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

spanish_stopwords = stopwords.words('spanish')

# 5. Vectorización para el gráfico 3D
tfidf = TfidfVectorizer(
    max_features=4000,
    ngram_range=(1,2),
    stop_words=spanish_stopwords
)
X_tfidf = tfidf.fit_transform(X)

# 6. Reducción de dimensionalidad a 3 componentes para visualización 3D
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_tfidf.toarray())

# 7. Graficar en 3D la distribución de los correos
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
colores = ['#1f77b4' if label == 0 else '#d62728' for label in y]
ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=colores, alpha=0.7, s=40, label='Correos')

ax.set_xlabel('Componente 1')
ax.set_ylabel('Componente 2')
ax.set_zlabel('Componente 3')
ax.set_title('Visualización 3D de Correos según TF-IDF + PCA')
# Crear leyenda personalizada
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker='o', color='w', label='No sospechoso', markerfacecolor='#1f77b4', markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='Sospechoso', markerfacecolor='#d62728', markersize=10)]
ax.legend(handles=legend_elements)
plt.tight_layout()
plt.savefig('visualizacion_3d_correos.png', dpi=300)
plt.show()

# 8. Pipeline de NLP + ML
pipeline = Pipeline([
    ('tfidf', tfidf),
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

# 9. Entrenamiento y medición de tiempo
start_train = time.time()
pipeline.fit(X_train, y_train)
end_train = time.time()
train_time = end_train - start_train

# 10. Evaluación y tiempo de predicción
start_pred = time.time()
y_pred = pipeline.predict(X_test)
end_pred = time.time()
pred_time = end_pred - start_pred
avg_pred_time = pred_time / len(X_test)

print("=== Matriz de confusión ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Reporte de Clasificación ===")
print(classification_report(y_test, y_pred, digits=4))

print("\n=== Métricas principales ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

print(f"\nTiempo de entrenamiento del modelo: {train_time:.4f} segundos")
print(f"Tiempo total de predicción en test: {pred_time:.4f} segundos")
print(f"Tiempo promedio de predicción por correo: {avg_pred_time*1000:.2f} ms")

# 11. Uso del modelo (ejemplo)
nuevo_correo = ["Estimado usuario, su cuenta ha sido bloqueada por motivos de seguridad. Por favor, haga clic en el enlace para verificar su información."]
start_single_pred = time.time()
prediccion = pipeline.predict(nuevo_correo)
end_single_pred = time.time()
single_pred_time = (end_single_pred - start_single_pred) * 1000  # ms

print("\n¿Es sospechoso el nuevo correo?:", "SI" if prediccion[0] == 1 else "NO")
print(f"Tiempo de respuesta para un correo nuevo: {single_pred_time:.2f} ms")
