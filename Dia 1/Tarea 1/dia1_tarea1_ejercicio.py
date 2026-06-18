"""
DOCSTRING:
---------
Script de análisis exploratorio básico (EDA) sobre el dataset Titanic.

Descripción:
Este script carga un archivo CSV llamado "titanic.csv" utilizando pandas y realiza
un análisis descriptivo inicial del conjunto de datos. Identifica automáticamente
las variables categóricas y numéricas, y genera resúmenes estadísticos para cada tipo
de variable.

Flujo del proceso:
1. Carga del dataset desde un archivo CSV.
2. Identificación de variables categóricas (tipo object).
3. Identificación de variables numéricas (int64 y float64).
4. Impresión de nombres de columnas por tipo.
5. Generación de frecuencias para variables categóricas.
6. Generación de estadísticas descriptivas para variables numéricas.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime información en consola).

Excepciones:
- FileNotFoundError: si el archivo "titanic.csv" no existe en la ruta indicada.
- ParserError: si el archivo CSV tiene formato inválido.
"""

import pandas as pd

# Carga del dataset Titanic desde archivo CSV local o ruta indicada
url = "titanic.csv"
df = pd.read_csv(url)

# ------------------------------------------------------------
# (Opcional) Visualización de información general del dataset
# ------------------------------------------------------------
# print("Conjunto de datos Info: \n")
# print(df.info())

# print("\n Vista previa del conjunto de datos:\n")
# print(df.head())

# ------------------------------------------------------------
# Separación de características según tipo de dato
# ------------------------------------------------------------

# Selección de columnas categóricas (tipo object)
categorical_features = df.select_dtypes(include=["object"]).columns

# Selección de columnas numéricas (int64 y float64)
numberical_features = df.select_dtypes(include=["int64", "float64"]).columns

# Impresión de características categóricas detectadas
print("\nCaracterísticas categóricas: ", categorical_features.tolist())

# Impresión de características numéricas detectadas
print("\nCaracterísticas numericas: ", numberical_features.tolist())

# ------------------------------------------------------------
# Resumen de variables categóricas
# ------------------------------------------------------------

print("\n Resumen de características categóricas:\n")

# Iteración sobre cada variable categórica para mostrar distribución de valores
for col in categorical_features:
    print(f"{col}:\n", df[col].value_counts(), "\n")
    
# ------------------------------------------------------------
# Resumen de variables numéricas
# ------------------------------------------------------------

print("\n Resumen de características numéricas:\n")

# Estadísticas descriptivas (count, mean, std, min, max, percentiles)
print(df[numberical_features].describe())