"""
DOCSTRING:
---------
Comparación de modelos de boosting (LightGBM, CatBoost y XGBoost)
aplicados al dataset Titanic con preprocesamiento de variables categóricas.

Descripción:
Este script entrena y compara tres modelos de gradient boosting modernos:
- LightGBM
- CatBoost
- XGBoost

sobre el dataset Titanic, utilizando variables seleccionadas y manejo de
valores faltantes. También se evalúa el comportamiento de CatBoost
con y sin codificación explícita de variables categóricas.

Flujo del proceso:
1. Carga del dataset Titanic.
2. Selección de variables predictoras y variable objetivo.
3. Tratamiento de valores faltantes (Age y Embarcado).
4. Codificación de variables categóricas mediante LabelEncoder.
5. Separación del dataset en entrenamiento y prueba.
6. Entrenamiento de modelo LightGBM.
7. Evaluación de LightGBM mediante accuracy.
8. Entrenamiento de modelo CatBoost con variables codificadas.
9. Evaluación de CatBoost.
10. Entrenamiento de modelo XGBoost.
11. Evaluación de XGBoost.
12. Entrenamiento adicional de CatBoost utilizando variables categóricas nativas.
13. Evaluación de CatBoost sin codificación explícita.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas de accuracy en consola).

Excepciones:
- FileNotFoundError: si no se encuentra el archivo "titanic.csv".
- KeyError: si las columnas definidas en features no existen en el dataset.
- ValueError: si los modelos reciben datos con formato incompatible.
- RuntimeError: si falla el entrenamiento de modelos boosting.

"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

# Carga del dataset Titanic desde archivo CSV
url = "titanic.csv"
df = pd.read_csv(url)

# ------------------------------------------------------------
# Definición de variables predictoras y objetivo
# ------------------------------------------------------------

features = ['Pclass','Sexo','Age','Fare', 'Embarcado']
target = 'Survived'

# ------------------------------------------------------------
# Tratamiento de valores faltantes
# ------------------------------------------------------------

# Imputación de valores faltantes en Age con la mediana
df.fillna({'Age': df['Age'].median()}, inplace=True)

# Imputación de valores faltantes en Embarcado con la moda
df.fillna({'Embarcado': df['Embarcado'].mode()[0]}, inplace=True)

# ------------------------------------------------------------
# Codificación de variables categóricas
# ------------------------------------------------------------

label_encoders = {}

# Aplicación de Label Encoding a columnas categóricas
for col in ['Sexo', 'Embarcado']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ------------------------------------------------------------
# Separación de dataset en variables predictoras y objetivo
# ------------------------------------------------------------

X = df[features]
y = df[target]

# División en conjunto de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Información de dimensiones del dataset
# ------------------------------------------------------------

print(f"Traing Data Shape: {X_train.shape}")
print(f"Test Data Shape: {X_test.shape}")

# ------------------------------------------------------------
# Entrenamiento modelo LightGBM
# ------------------------------------------------------------

lgb_model = lgb.LGBMClassifier()

# Ajuste del modelo
lgb_model.fit(X_train, y_train)

# Predicción con LightGBM
lgb_pred = lgb_model.predict(X_test)

# Evaluación del modelo LightGBM
print(f"LightGBM Exactitud: {accuracy_score(y_test, lgb_pred):.4f}")

# ------------------------------------------------------------
# Entrenamiento modelo CatBoost (con features codificadas)
# ------------------------------------------------------------

# Definición de variables categóricas para CatBoost
cat_features = ['Pclass', 'Sexo', 'Embarcado']

cat_model = CatBoostClassifier(cat_features=cat_features, verbose=0)

# Entrenamiento del modelo CatBoost
cat_model.fit(X_train, y_train)

# Predicción con CatBoost
cat_pred = cat_model.predict(X_test)

# Evaluación del modelo CatBoost
print(f"CatBoost Exactitud: {accuracy_score(y_test, cat_pred):.4f}")

# ------------------------------------------------------------
# Entrenamiento modelo XGBoost
# ------------------------------------------------------------

xgb_model = XGBClassifier(eval_metric='logloss')

# Ajuste del modelo XGBoost
xgb_model.fit(X_train, y_train)

# Predicción con XGBoost
xgb_pred = xgb_model.predict(X_test)

# Evaluación del modelo XGBoost
print(f"XGBoost Exactitud: {accuracy_score(y_test, xgb_pred):.4f}")

# ------------------------------------------------------------
# CatBoost sin codificación previa (variables categóricas nativas)
# ------------------------------------------------------------

cat_model_native = CatBoostClassifier(
    cat_features=['Sexo', 'Embarcado'],
    verbose=0
)

# Entrenamiento con variables categóricas nativas
cat_model_native.fit(X_train, y_train)

# Predicción del modelo CatBoost nativo
cat_preds_native = cat_model_native.predict(X_test)

# Evaluación del modelo CatBoost nativo
print(f"CatBoost Native Exactitud: {accuracy_score(y_test, cat_preds_native):.4f}")