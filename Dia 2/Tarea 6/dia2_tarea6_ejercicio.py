"""
DOCSTRING:
---------
Clasificación binaria con datos desbalanceados utilizando Random Forest
y técnica de sobremuestreo SMOTE para mejorar el desempeño del modelo.

Descripción:
Este script entrena un modelo de clasificación sobre un dataset de fraude
en transacciones de tarjetas de crédito, el cual presenta un fuerte desbalance
entre clases. Para mitigar este problema, se utiliza SMOTE (Synthetic Minority
Over-sampling Technique).

Se evalúa el modelo tanto con datos originales como con datos balanceados.

Flujo del proceso:
1. Carga del dataset de transacciones de crédito desde URL.
2. Exploración inicial del dataset (estructura y distribución de clases).
3. Separación en variables predictoras (X) y variable objetivo (y).
4. División en conjunto de entrenamiento y prueba.
5. Entrenamiento de Random Forest con class_weight balanceado.
6. Predicción y evaluación mediante classification report.
7. Cálculo de métrica ROC-AUC.
8. Aplicación de SMOTE para balanceo del dataset de entrenamiento.
9. Visualización de nueva distribución de clases.
10. Entrenamiento de Random Forest con datos balanceados.
11. Evaluación del modelo con SMOTE.
12. Comparación mediante classification report y ROC-AUC.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas y estadísticas en consola).

Excepciones:
- HTTPError: si no se puede descargar el dataset desde la URL.
- ValueError: si SMOTE o el modelo reciben datos inválidos.
- KeyError: si la columna objetivo no existe en el dataset.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE

# ------------------------------------------------------------
# Carga del dataset de fraude en tarjetas de crédito
# ------------------------------------------------------------

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)

# ------------------------------------------------------------
# Exploración inicial del dataset
# ------------------------------------------------------------

print("Conjunto de datos Info:\n")
print(df.info())

# Distribución de clases del dataset
print("\n Class Distribution:\n")

# Nota: se espera que la columna objetivo sea 'Class'
print(df["Class"].value_counts())

# ------------------------------------------------------------
# Separación de variables predictoras y objetivo
# ------------------------------------------------------------

X = df.drop(columns=['Class'])
y = df['Class']

# División en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Entrenamiento modelo Random Forest (datos originales)
# ------------------------------------------------------------

rf_model = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

# Ajuste del modelo
rf_model.fit(X_train, y_train)

# Predicción sobre datos de prueba
y_pred = rf_model.predict(X_test)

# Evaluación del modelo sin balanceo
print("\n CLassification Report:\n")
print(classification_report(y_test, y_pred))

# Cálculo de ROC-AUC
roc_auc = roc_auc_score(
    y_test,
    rf_model.predict_proba(X_test)[:, 1]
)

print(f"ROC-AUC: {roc_auc:.2f}")

# ------------------------------------------------------------
# Aplicación de SMOTE para balanceo de clases
# ------------------------------------------------------------

smote = SMOTE(random_state=42)

# Generación de dataset balanceado
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# Visualización de nueva distribución de clases
print("\n Class Distribution After SMOTE: \n")
print(pd.Series(y_resampled).value_counts())

# ------------------------------------------------------------
# Entrenamiento modelo Random Forest con SMOTE
# ------------------------------------------------------------

rf_model_smote = RandomForestClassifier(random_state=42)

# Ajuste del modelo con datos balanceados
rf_model_smote.fit(X_resampled, y_resampled)

# Predicción con modelo balanceado
y_pred_smote = rf_model_smote.predict(X_test)

# Evaluación del modelo con SMOTE
print("\n CLassification Report (SMOTE):\n")
print(classification_report(y_test, y_pred_smote))

# Cálculo de ROC-AUC con SMOTE
roc_auc_smote = roc_auc_score(
    y_test,
    rf_model_smote.predict_proba(X_test)[:, 1]
)

print(f"ROC-AUC (SMOTE): {roc_auc_smote:.2f}")