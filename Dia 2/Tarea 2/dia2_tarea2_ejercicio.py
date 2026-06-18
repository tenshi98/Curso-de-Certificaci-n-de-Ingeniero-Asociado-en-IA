"""
DOCSTRING:
---------
Clasificación binaria utilizando Random Forest sobre el dataset Breast Cancer,
incluyendo evaluación del modelo y optimización de hiperparámetros mediante GridSearchCV.

Descripción:
Este script carga el dataset Breast Cancer desde sklearn y entrena un modelo
de Random Forest Classifier para predecir si un tumor es maligno o benigno.

El flujo incluye evaluación inicial del modelo y posteriormente una búsqueda
de hiperparámetros mediante validación cruzada.

Flujo del proceso:
1. Carga del dataset Breast Cancer.
2. Separación en variables predictoras (X) y variable objetivo (y).
3. División del dataset en entrenamiento y prueba.
4. Entrenamiento de un modelo Random Forest.
5. Predicción sobre el conjunto de prueba.
6. Evaluación mediante accuracy y classification report.
7. Definición de un grid de hiperparámetros.
8. Optimización del modelo con GridSearchCV.
9. Evaluación mediante validación cruzada.
10. Impresión de mejores parámetros y mejor score.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas en consola).

Excepciones:
- ValueError: si los parámetros del modelo no son válidos.
- KeyError: si el grid contiene parámetros no soportados por el estimador.
- NotFittedError: si se intenta predecir sin entrenamiento previo.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

# Carga del dataset Breast Cancer desde sklearn
data = load_breast_cancer()

# Separación de variables predictoras y variable objetivo
X, y = data.data, data.target

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# (Opcional) Información del dataset
# ------------------------------------------------------------

# print("Características:", data.feature_names)
# print("Classes: ", data.target_names)

# ------------------------------------------------------------
# Entrenamiento del modelo Random Forest
# ------------------------------------------------------------

rf_model = RandomForestClassifier(random_state=42)

# Ajuste del modelo con datos de entrenamiento
rf_model.fit(X_train, y_train)

# ------------------------------------------------------------
# Predicción sobre el conjunto de prueba
# ------------------------------------------------------------

y_pred = rf_model.predict(X_test)

# ------------------------------------------------------------
# Evaluación del modelo
# ------------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("Random Forest Exactitud: ", accuracy)

# Reporte de métricas de clasificación
print("\n Informe de clasificación: \n", classification_report(y_test, y_pred))

# ------------------------------------------------------------
# Búsqueda de hiperparámetros (Grid Search)
# ------------------------------------------------------------

# Definición del espacio de hiperparámetros a evaluar
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'max_features': ['sqrt', 'log2', 'None']
}

# Configuración de GridSearchCV para Random Forest
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Entrenamiento del modelo con búsqueda de hiperparámetros
grid_search.fit(X_train, y_train)

# ------------------------------------------------------------
# Resultados de optimización
# ------------------------------------------------------------

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation Exactitud: {grid_search.best_score_}")