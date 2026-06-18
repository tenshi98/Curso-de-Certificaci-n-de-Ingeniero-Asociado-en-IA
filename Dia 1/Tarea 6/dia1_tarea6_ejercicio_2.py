"""
DOCSTRING:
---------
Modelo de regresión lineal para predicción de precios de viviendas utilizando
el dataset California Housing, con evaluación mediante métricas de regresión.

Descripción:
Este script carga el dataset California Housing desde sklearn y entrena un modelo
de regresión lineal para predecir el valor medio de viviendas (target continuo).

El modelo es evaluado utilizando métricas estándar de regresión:
- Error Absoluto Medio (MAE)
- Error Cuadrático Medio (MSE)
- Coeficiente de determinación (R²)

Flujo del proceso:
1. Carga del dataset California Housing.
2. Separación en variables predictoras (X) y variable objetivo (y).
3. División del dataset en entrenamiento y prueba.
4. Entrenamiento de un modelo de regresión lineal.
5. Predicción sobre el conjunto de prueba.
6. Evaluación del modelo mediante MAE, MSE y R².
7. Impresión de resultados en consola.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas en consola).

Excepciones:
- ValueError: si los datos no son válidos para el modelo de regresión lineal.
- NotFittedError: si el modelo intenta predecir sin entrenamiento previo.
"""

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Carga del dataset California Housing desde sklearn
data = fetch_california_housing()

# Separación de variables predictoras y variable objetivo
X, y = data.data, data.target

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Entrenamiento del modelo de regresión lineal
# ------------------------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------------------------------------------
# Predicción sobre el conjunto de prueba
# ------------------------------------------------------------

y_pred = model.predict(X_test)

# ------------------------------------------------------------
# Evaluación del modelo mediante métricas de regresión
# ------------------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Impresión de resultados finales
print(f"Error absoluto medio (MAE): {mae:.2f}")
print(f"Error cuadrático medio (MSE): {mse:.2f}")
print(f"Puntuación R2(R2): {r2:.2f}")