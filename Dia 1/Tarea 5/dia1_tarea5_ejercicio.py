"""
DOCSTRING:
---------
Modelo de regresión lineal con transformación polinómica aplicado al dataset
de bicicletas compartidas (Bike Sharing Dataset).

Descripción:
Este script realiza un análisis de regresión para predecir la variable objetivo
"cnt" (cantidad de bicicletas alquiladas) utilizando la variable "temp"
(temperatura). Además, compara el rendimiento de un modelo lineal simple
frente a un modelo con transformación polinómica de grado 2.

También se generan nuevas variables temporales a partir de una columna de fecha.

Flujo del proceso:
1. Carga del dataset desde archivo CSV.
2. Conversión de la columna de fecha a formato datetime.
3. Creación de variables derivadas: día de la semana, mes y año.
4. Selección de variables predictoras y variable objetivo.
5. Aplicación de transformación polinómica (grado 2).
6. División del dataset en entrenamiento y prueba.
7. Entrenamiento de modelo de regresión lineal con datos originales.
8. Entrenamiento de modelo de regresión lineal con datos polinómicos.
9. Evaluación de ambos modelos mediante MSE (Mean Squared Error).
10. Comparación final de resultados.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas en consola).

Excepciones:
- FileNotFoundError: si no se encuentra el archivo CSV del dataset.
- ValueError: si los datos no son válidos para la regresión lineal o transformación polinómica.
"""

import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Carga del dataset Bike Sharing desde archivo CSV
df = pd.read_csv("dia1_tarea5_bicicleta_compartida.csv")

# ------------------------------------------------------------
# (Opcional) Información general del dataset
# ------------------------------------------------------------

# print("Conjunto de datos Info:")
# print(df.info())

# print("\n Vista previa del conjunto de datos:")
# print(df.head())

# ------------------------------------------------------------
# Transformación de la columna de fecha
# ------------------------------------------------------------

# Conversión de la columna 'dteday' a formato datetime
df['dteday'] = pd.to_datetime(df['dteday'])

# Creación de variables derivadas desde la fecha
df['day_of_week'] = df['dteday'].dt.day_name()
df['month'] = df['dteday'].dt.month
df['year'] = df['dteday'].dt.year

# Visualización de nuevas variables generadas desde fecha
# print("\n New Features Derived from Date Column")
# print(df[['dteday', 'day_of_week', 'month', 'year']].head())

# ------------------------------------------------------------
# Selección de variables predictoras y objetivo
# ------------------------------------------------------------

X = df[['temp']]
y = df['cnt']

# ------------------------------------------------------------
# Transformación polinómica de las variables
# ------------------------------------------------------------

poly = PolynomialFeatures(degree=2, include_bias=False)

# Generación de características polinómicas (temp y temp^2)
X_poly = poly.fit_transform(X)

# Visualización opcional de transformación
# print("\n Original and Polynomial Features")
# print(pd.DataFrame(X_poly, columns=['temp', 'temp^2']).head())

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# División equivalente para variables polinómicas
X_poly_train, X_poly_test = train_test_split(
    X_poly, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Entrenamiento y evaluación modelo con variables originales
# ------------------------------------------------------------

model_original = LinearRegression()
model_original.fit(X_train, y_train)

# Predicción con modelo lineal simple
y_pred_original = model_original.predict(X_test)

# Cálculo de error cuadrático medio
mse_original = mean_squared_error(y_test, y_pred_original)

# ------------------------------------------------------------
# Entrenamiento y evaluación modelo con variables polinómicas
# ------------------------------------------------------------

model_poly = LinearRegression()
model_poly.fit(X_poly_train, y_train)

# Predicción con modelo polinómico
y_pred_poly = model_poly.predict(X_poly_test)

# Cálculo de error cuadrático medio para modelo polinómico
mse_poly = mean_squared_error(y_test, y_pred_poly)

# ------------------------------------------------------------
# Comparación de resultados
# ------------------------------------------------------------

print(f"MSE original: {mse_original:.2f}")
print(f"MSE Polynomial: {mse_poly:.2f}")