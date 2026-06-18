"""
DOCSTRING:
---------
Clasificación binaria utilizando XGBoost y modelos de Gradient Boosting sobre
el dataset Breast Cancer, incluyendo evaluación y optimización de hiperparámetros.

Descripción:
Este script entrena un modelo de clasificación binaria utilizando XGBoost
sobre el dataset Breast Cancer, y compara su desempeño con un modelo
Gradient Boosting de sklearn.

Además, incluye una búsqueda de hiperparámetros mediante GridSearchCV
utilizando XGBClassifier.

Flujo del proceso:
1. Carga del dataset Breast Cancer.
2. Separación en variables predictoras (X) y variable objetivo (y).
3. División del dataset en entrenamiento y prueba.
4. Conversión de datos a formato DMatrix para XGBoost.
5. Entrenamiento de modelo XGBoost nativo (xgb.train).
6. Predicción y evaluación del modelo XGBoost.
7. Definición de grid de hiperparámetros para XGBClassifier.
8. Optimización mediante GridSearchCV.
9. Entrenamiento de modelo Gradient Boosting (sklearn).
10. Evaluación del modelo Gradient Boosting.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas en consola).

Excepciones:
- ValueError: si los datos no son compatibles con XGBoost o sklearn models.
- KeyError: si los hiperparámetros del grid no son válidos para XGBClassifier.
- RuntimeError: si falla el entrenamiento del booster XGBoost.
"""

import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier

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
# Conversión del dataset a formato DMatrix (XGBoost nativo)
# ------------------------------------------------------------

dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# ------------------------------------------------------------
# Entrenamiento del modelo XGBoost (API nativa)
# ------------------------------------------------------------

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 3,
    'eta': 0.1
}

# Entrenamiento del booster XGBoost
xgb_model = xgb.train(params, dtrain, num_boost_round=100)

# ------------------------------------------------------------
# Predicción con modelo XGBoost
# ------------------------------------------------------------

y_pred = (xgb_model.predict(dtest) > 0.5).astype(int)

# Evaluación del modelo XGBoost
accuracy = accuracy_score(y_test, y_pred)

print(f"XGBoost Exactitud: {accuracy}")

print("\nInforme de clasificación: \n", classification_report(y_test, y_pred))

# ------------------------------------------------------------
# Búsqueda de hiperparámetros (Grid Search)
# ------------------------------------------------------------

param_grid = {
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# Inicialización del modelo XGBClassifier para GridSearchCV
xgb_clf = XGBClassifier(eval_metric='logloss', random_state=42)

# Configuración de GridSearchCV
grid_search = GridSearchCV(
    estimator=xgb_clf,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Entrenamiento con búsqueda de hiperparámetros
grid_search.fit(X_train, y_train)

# ------------------------------------------------------------
# Resultados de optimización
# ------------------------------------------------------------

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation Exactitud: {grid_search.best_score_}")

# ------------------------------------------------------------
# Entrenamiento modelo Gradient Boosting
# ------------------------------------------------------------

gb_model = GradientBoostingClassifier(random_state=42)

# Ajuste del modelo Gradient Boosting
gb_model.fit(X_train, y_train)

# Predicción Gradient Boosting
y_pred_gb = gb_model.predict(X_test)

# Evaluación Gradient Boosting
accuracy_gb = accuracy_score(y_test, y_pred_gb)

print(f"Gradient Boosting Exactitud: {accuracy_gb}")