"""
DOCSTRING:
---------
Análisis de selección de características utilizando el dataset Diabetes
y múltiples técnicas estadísticas y basadas en modelos.

Descripción:
Este script carga el dataset Diabetes desde sklearn y realiza un análisis
comparativo de importancia de variables predictoras utilizando tres enfoques:

1. Matriz de correlación (Pearson).
2. Información mutua (Mutual Information Regression).
3. Importancia de características mediante Random Forest Regressor.

El objetivo es evaluar qué variables tienen mayor relevancia respecto
a la variable objetivo continua del dataset.

Flujo del proceso:
1. Carga del dataset Diabetes.
2. Construcción de DataFrame con variables predictoras y objetivo.
3. Cálculo de matriz de correlación entre variables.
4. Selección de variables correlacionadas con la variable objetivo.
5. Separación de variables predictoras (X) y variable objetivo (y).
6. Cálculo de información mutua entre variables y objetivo.
7. Entrenamiento de modelo Random Forest Regressor.
8. Extracción de importancia de variables desde el modelo.
9. Visualización de la importancia mediante gráfico de barras horizontales.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime resultados y genera visualizaciones).

Excepciones:
- ValueError: si los datos no son válidos para los modelos de sklearn.
- ImportError: si no están disponibles las librerías necesarias para visualización o modelos.
"""

from sklearn.datasets import load_diabetes
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

# Carga del dataset Diabetes desde sklearn
data = load_diabetes()

# Construcción del DataFrame con variables predictoras
df = pd.DataFrame(data.data, columns=data.feature_names)

# Agregación de variable objetivo al DataFrame
df['target'] = data.target

# ------------------------------------------------------------
# (Opcional) Visualización de datos y estructura del dataset
# ------------------------------------------------------------

# print(df.head())
# print(df.info())

# ------------------------------------------------------------
# Cálculo de matriz de correlación (Pearson)
# ------------------------------------------------------------

correlation_matrix = df.corr()

# ------------------------------------------------------------
# Visualización de matriz de correlación mediante heatmap
# ------------------------------------------------------------

# plt.figure(figsize=(10,8))
# sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm")
# plt.title("Correlation Matrix")
# plt.show()

# Selección de correlaciones ordenadas con la variable objetivo
correlated_features = correlation_matrix['target'].sort_values(ascending=False)

# print("Features Most Correlated with Objetivo:")
# print(correlated_features)

# ------------------------------------------------------------
# Separación de variables predictoras y variable objetivo
# ------------------------------------------------------------

X = df.drop(columns=['target'])
y = df['target']

# ------------------------------------------------------------
# Cálculo de información mutua entre variables y objetivo
# ------------------------------------------------------------

mutual_info = mutual_info_regression(X, y)

# Construcción de DataFrame para visualización de resultados
mi_df = pd.DataFrame({
    'Feature': X.columns,
    "Mutual Information": mutual_info
})

# Ordenamiento de variables según información mutua
mi_df = mi_df.sort_values(by="Mutual Information", ascending=False)

# print("Mutual Information Scores:")
# print(mi_df)

# ------------------------------------------------------------
# Entrenamiento de modelo Random Forest para importancia de variables
# ------------------------------------------------------------

from sklearn.ensemble import RandomForestRegressor
import numpy as np

model = RandomForestRegressor(random_state=42)

# Ajuste del modelo con todas las variables
model.fit(X, y)

# Extracción de importancia de variables desde el modelo entrenado
feature_importance = model.feature_importances_

# Construcción de DataFrame con importancias
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_importance
})

# Ordenamiento de variables por importancia
importance_df = importance_df.sort_values(by='Importance', ascending=False)

# Impresión de resultados de importancia de variables
print("Importancia de las características del bosque aleatorio:")
print(importance_df)

# ------------------------------------------------------------
# Visualización de importancia de características
# ------------------------------------------------------------

plt.figure(figsize=(10,6))

# Gráfico de barras horizontales para importancia de variables
plt.barh(importance_df['Feature'], importance_df['Importance'])

# Invertir eje Y para mostrar mayor importancia arriba
plt.gca().invert_yaxis()

plt.title("Importancia de las características del bosque aleatorio")

# Mostrar gráfico final
plt.show()