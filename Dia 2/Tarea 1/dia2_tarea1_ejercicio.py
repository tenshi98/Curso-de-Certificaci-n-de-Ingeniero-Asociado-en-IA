"""
DOCSTRING:
---------
Clasificación multiclase utilizando un modelo de ensamble (Voting Classifier)
sobre el dataset Iris, comparando el rendimiento con modelos individuales.

Descripción:
Este script entrena tres modelos de clasificación distintos sobre el dataset Iris:
- Regresión Logística
- Árbol de Decisión
- K-Nearest Neighbors (k-NN)

Posteriormente, estos modelos se combinan mediante un ensamble tipo VotingClassifier
con votación dura (hard voting), donde la clase final se determina por mayoría.

El objetivo es comparar la precisión de cada modelo individual frente al modelo
de ensamble.

Flujo del proceso:
1. Carga del dataset Iris.
2. Separación en variables predictoras y objetivo.
3. División en entrenamiento y prueba.
4. Estandarización de variables predictoras.
5. Entrenamiento de tres modelos individuales.
6. Construcción de un modelo de ensamble (VotingClassifier).
7. Entrenamiento del modelo de ensamble.
8. Predicción con el modelo de ensamble.
9. Evaluación de accuracy del ensamble.
10. Evaluación de accuracy de cada modelo individual.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas de desempeño en consola).

Excepciones:
- ValueError: si los datos no son compatibles con los modelos de clasificación.
- NotFittedError: si se intenta predecir con un modelo no entrenado.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# Carga del dataset Iris desde sklearn
data = load_iris()

# Separación de variables predictoras y variable objetivo
X, y = data.data, data.target

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Escalado de variables predictoras
# ------------------------------------------------------------

scaler = StandardScaler()

# Ajuste del scaler en entrenamiento
X_train = scaler.fit_transform(X_train)

# Transformación del conjunto de prueba
X_test = scaler.transform(X_test)

# ------------------------------------------------------------
# Entrenamiento de modelos individuales
# ------------------------------------------------------------

# Modelo de regresión logística
log_model = LogisticRegression()

# Árbol de decisión
dt_model = DecisionTreeClassifier()

# K-Nearest Neighbors
knn_model = KNeighborsClassifier()

# Ajuste de cada modelo con datos de entrenamiento
log_model.fit(X_train, y_train)
dt_model.fit(X_train, y_train)
knn_model.fit(X_train, y_train)

# ------------------------------------------------------------
# Construcción del modelo de ensamble (Voting Classifier)
# ------------------------------------------------------------

ensemble_model = VotingClassifier(
    estimators=[
        ('log_reg', log_model),
        ('decision_tree', dt_model),
        ('knn', knn_model)
    ],
    voting='hard'
)

# Entrenamiento del modelo de ensamble
ensemble_model.fit(X_train, y_train)

# ------------------------------------------------------------
# Predicción con el modelo de ensamble
# ------------------------------------------------------------

y_pred_ensemble = ensemble_model.predict(X_test)

# Evaluación del modelo de ensamble
accuracy = accuracy_score(y_test, y_pred_ensemble)

# ------------------------------------------------------------
# Evaluación de modelos individuales
# ------------------------------------------------------------

y_pred_log = log_model.predict(X_test)
y_pred_dt = dt_model.predict(X_test)
y_pred_knn = knn_model.predict(X_test)

# Impresión de métricas de accuracy
print(f"Exactitud de la regresión logística: {accuracy_score(y_test, y_pred_log):.2f}")
print(f"Decision Tree Exactitud: {accuracy_score(y_test, y_pred_dt):.2f}")
print(f"k-NN Exactitud: {accuracy_score(y_test, y_pred_knn):.2f}")
print(f"Ensemble Model Exactitud: {accuracy:.2f}")