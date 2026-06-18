"""
DOCSTRING:
---------
Pipeline de preprocesamiento de variables categóricas y clasificación binaria
utilizando el dataset Titanic y un modelo de regresión logística.

Descripción:
Este script carga el dataset Titanic desde un archivo CSV y realiza diferentes
técnicas de codificación de variables categóricas, incluyendo:

1. One-Hot Encoding para variables categóricas nominales.
2. Label Encoding para variables ordinales o categóricas discretas.
3. Frequency Encoding para variables basadas en la frecuencia de aparición.

Posteriormente, se construye un modelo de regresión logística para predecir
la variable objetivo "Survived", utilizando el dataset transformado.

Flujo del proceso:
1. Carga del dataset Titanic.
2. Visualización de información general del dataset.
3. Aplicación de One-Hot Encoding a variables 'Sex' y 'Embarked'.
4. Aplicación de Label Encoding a la variable 'Pclass'.
5. Aplicación de Frequency Encoding a la variable 'Ticket'.
6. Preparación de variables predictoras (X) y variable objetivo (y).
7. División del dataset en entrenamiento y prueba.
8. Entrenamiento de un modelo de regresión logística.
9. Evaluación del modelo mediante accuracy.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime información en consola).

Excepciones:
- FileNotFoundError: si no se encuentra el archivo "titanic.csv".
- ValueError: si los datos no son compatibles con el modelo de regresión logística.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Carga del dataset Titanic desde archivo CSV
url = "titanic.csv"
df = pd.read_csv(url)

# ------------------------------------------------------------
# Información general del dataset
# ------------------------------------------------------------

print("Conjunto de datos Info:")
print(df.info())

# Muestra de las primeras filas del dataset
print("\n Vista previa del conjunto de datos:")
print(df.head())

# ------------------------------------------------------------
# One-Hot Encoding para variables categóricas nominales
# ------------------------------------------------------------

df_one_hot = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

# Visualización del dataset codificado con One-Hot Encoding
print("\n Conjunto de datos codificado en formato one-hot:")
print(df_one_hot.head())

# ------------------------------------------------------------
# Label Encoding para variable categórica ordinal
# ------------------------------------------------------------

label_encoder = LabelEncoder()

# Codificación de la variable Pclass
df['Pclass_encoded'] = label_encoder.fit_transform(df['Pclass'])

# Visualización de la codificación de Pclass
print("\n Etiqueta codificada Conjunto de datos:")
print(df[['Pclass', 'Pclass_encoded']].head())

# ------------------------------------------------------------
# Frequency Encoding para variable Ticket
# ------------------------------------------------------------

# Cálculo de frecuencia de aparición de cada valor de Ticket
df['Ticket_frequency'] = df['Ticket'].map(df['Ticket'].value_counts())

# Visualización de la variable codificada por frecuencia
print("\n Característica codificada en frecuencia: ")
print(df[['Ticket', 'Ticket_frequency']].head())

# ------------------------------------------------------------
# Preparación de variables para el modelo
# ------------------------------------------------------------

# Eliminación de columnas no utilizadas en el modelo
X = df_one_hot.drop(columns=['Survived', 'Name', 'Ticket', 'Cabin', 'Age'])

# Variable objetivo (supervivencia)
y = df['Survived']

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Entrenamiento del modelo de regresión logística
# ------------------------------------------------------------

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predicción sobre el conjunto de prueba
y_pred = model.predict(X_test)

# Evaluación del modelo
print("Precisión con codificación one-hot:", accuracy_score(y_test, y_pred))