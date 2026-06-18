"""
DOCSTRING:
---------
Ejemplo de clasificación supervisada utilizando el dataset Iris y el algoritmo k-NN
(K-Nearest Neighbors), evaluando el impacto de diferentes técnicas de escalado
en el rendimiento del modelo.

Descripción:
Este script carga el dataset Iris desde sklearn, lo transforma en un DataFrame de pandas
y realiza un análisis descriptivo básico. Luego entrena un clasificador k-NN en tres
escenarios distintos:

1. Datos originales (sin escalado)
2. Datos con normalización Min-Max Scaling
3. Datos con estandarización (StandardScaler)

Finalmente, evalúa el rendimiento de cada modelo utilizando accuracy.

Flujo del proceso:
1. Carga del dataset Iris.
2. Conversión de datos a DataFrame para análisis.
3. División en conjunto de entrenamiento y prueba.
4. Entrenamiento y evaluación de k-NN sin escalado.
5. Aplicación de MinMaxScaler y evaluación del modelo.
6. Aplicación de StandardScaler y evaluación del modelo.
7. Impresión de métricas de accuracy para cada caso.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime resultados en consola).

Excepciones:
- ValueError: si los datos no son válidos para el modelo k-NN.
- NotFittedError: si se intenta predecir con un modelo no entrenado.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pandas as pd

# Carga del dataset Iris desde sklearn
data = load_iris()

# Conversión del dataset a DataFrame para análisis exploratorio
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# ------------------------------------------------------------
# Visualización de información general del dataset
# ------------------------------------------------------------

print("Conjunto de datos Info:")
print(X.describe())

# Muestra de nombres de las clases objetivo
print("\n Clases objetivo:", data.target_names)

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba (sin escalado)
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Entrenamiento del modelo k-NN con datos originales
# ------------------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predicción sobre el conjunto de prueba
y_pred = knn.predict(X_test)

# Evaluación del modelo sin escalado
print("Precisión sin escalado:", accuracy_score(y_test, y_pred))

# ------------------------------------------------------------
# Aplicación de escalado Min-Max
# ------------------------------------------------------------

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# División del dataset escalado
X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Entrenamiento del modelo k-NN con datos escalados Min-Max
knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train_scaled)

# Predicción con datos escalados Min-Max
y_pred_scaled = knn_scaled.predict(X_test_scaled)

# Evaluación del modelo con Min-Max Scaling
print("Precisión con escalado mínimo-máximo:", accuracy_score(y_test_scaled, y_pred_scaled))

# ------------------------------------------------------------
# Aplicación de estandarización (StandardScaler)
# ------------------------------------------------------------

scaler = StandardScaler()
X_stand = scaler.fit_transform(X)

# División del dataset estandarizado
X_train_std, X_test_std, y_train_std, y_test_std = train_test_split(
    X_stand, y, test_size=0.2, random_state=42
)

# Entrenamiento del modelo k-NN con datos estandarizados
knn_stand = KNeighborsClassifier(n_neighbors=5)
knn_stand.fit(X_train_std, y_train_std)

# Predicción con datos estandarizados
y_pred_std = knn_stand.predict(X_test_std)

# Evaluación del modelo con estandarización
print("Precisión con estandarización:", accuracy_score(y_test_std, y_pred_std))