"""
DOCSTRING:
---------
Clasificación binaria utilizando modelos de ensamble (Gradient Boosting y Random Forest)
sobre el dataset Breast Cancer, incluyendo evaluación y optimización de hiperparámetros.

Descripción:
Este script entrena y compara dos modelos de clasificación sobre el dataset Breast Cancer:
- Gradient Boosting Classifier
- Random Forest Classifier

Además, realiza optimización de hiperparámetros mediante GridSearchCV
para el modelo Gradient Boosting.

Flujo del proceso:
1. Carga del dataset Breast Cancer.
2. Separación en variables predictoras (X) y variable objetivo (y).
3. División en conjunto de entrenamiento y prueba.
4. Entrenamiento de modelo Gradient Boosting.
5. Predicción y evaluación del modelo Gradient Boosting.
6. Definición de grid de hiperparámetros.
7. Optimización mediante GridSearchCV.
8. Entrenamiento de modelo Random Forest.
9. Predicción y evaluación del modelo Random Forest.
10. Impresión de resultados de ambos modelos.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas en consola).

Excepciones:
- ValueError: si los hiperparámetros no son válidos para el modelo.
- NotFittedError: si se intenta predecir sin entrenamiento previo.
- KeyError: si el grid contiene parámetros inexistentes en el estimador.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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
# Información del dataset
# ------------------------------------------------------------

print(f"Características: {data.feature_names}")
print(f"Classes: {data.target_names}")

# ------------------------------------------------------------
# Entrenamiento del modelo Gradient Boosting
# ------------------------------------------------------------

gb_model = GradientBoostingClassifier(random_state=42)

# Ajuste del modelo con datos de entrenamiento
gb_model.fit(X_train, y_train)

# ------------------------------------------------------------
# Predicción y evaluación Gradient Boosting
# ------------------------------------------------------------

y_pred_gb = gb_model.predict(X_test)

accuracy_gb = accuracy_score(y_test, y_pred_gb)

print(f"Gradient Boosting Exactitud: {accuracy_gb}")

print("\n Informe de clasificación: \n", classification_report(y_test, y_pred_gb))

# ------------------------------------------------------------
# Búsqueda de hiperparámetros (Grid Search)
# ------------------------------------------------------------

# Definición del espacio de búsqueda para Gradient Boosting
param_grid = {
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7]
}

# Configuración de GridSearchCV
grid_search = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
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

# ------------------------------------------------------------
# Entrenamiento modelo Random Forest
# ------------------------------------------------------------

rf_model = RandomForestClassifier(random_state=42)

# Ajuste del modelo Random Forest
rf_model.fit(X_train, y_train)

# ------------------------------------------------------------
# Predicción y evaluación Random Forest
# ------------------------------------------------------------

y_pred_rf = rf_model.predict(X_test)

accuracy_rf = accuracy_score(y_test, y_pred_rf)

print(f"Random Forest Exactitud: {accuracy_rf}")