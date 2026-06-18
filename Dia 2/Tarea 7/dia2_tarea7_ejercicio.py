"""
DOCSTRING:
---------
Pipeline de clasificación binaria para predicción de churn (cancelación de clientes)
utilizando técnicas de preprocesamiento, balanceo de clases (SMOTE) y múltiples modelos
de machine learning.

Descripción:
Este script entrena y compara tres modelos de clasificación sobre un dataset de churn
de telecomunicaciones:

- Random Forest Classifier
- XGBoost Classifier
- LightGBM Classifier

Incluye preprocesamiento de datos, codificación de variables categóricas, escalado
de variables numéricas y balanceo de clases mediante SMOTE.

Flujo del proceso:
1. Carga del dataset de churn desde archivo CSV.
2. Exploración inicial del dataset (estructura y distribución de clases).
3. Conversión de la variable TotalCharges a numérico.
4. Imputación de valores faltantes en TotalCharges.
5. Codificación de variables categóricas mediante LabelEncoder.
6. Codificación de la variable objetivo (Churn).
7. Escalado de variables numéricas con StandardScaler.
8. Separación en variables predictoras (X) y objetivo (y).
9. División del dataset en entrenamiento y prueba.
10. Aplicación de SMOTE para balanceo del conjunto de entrenamiento.
11. Entrenamiento de modelo Random Forest.
12. Entrenamiento de modelo XGBoost.
13. Entrenamiento de modelo LightGBM.
14. Evaluación de modelos mediante classification report.
15. Comparación de desempeño mediante ROC-AUC.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas y resultados en consola).

Excepciones:
- FileNotFoundError: si no se encuentra el archivo "telco_data.csv".
- ValueError: si los datos contienen valores no convertibles o incompatibles.
- KeyError: si faltan columnas esperadas como 'Churn'.
- RuntimeError: si falla el entrenamiento de modelos o SMOTE.

"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, roc_auc_score

# ------------------------------------------------------------
# Carga del dataset de churn de telecomunicaciones
# ------------------------------------------------------------

df = pd.read_csv("telco_data.csv")

# ------------------------------------------------------------
# Exploración inicial del dataset
# ------------------------------------------------------------

print("Conjunto de datos Info: \n")
print(df.info())

print("\n Class Distribution: \n")
print(df['Churn'].value_counts())

print("\n Sample Data:\n", df.head())

# ------------------------------------------------------------
# Tratamiento de valores faltantes
# ------------------------------------------------------------

# Conversión de TotalCharges a tipo numérico
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Imputación de valores faltantes con la mediana
df.fillna({'TotalCharges': df['TotalCharges'].median()}, inplace=True)

# ------------------------------------------------------------
# Codificación de variables categóricas
# ------------------------------------------------------------

label_encoder = LabelEncoder()

# Codificación de todas las variables categóricas excepto la variable objetivo
for column in df.select_dtypes(include=['object']).columns:
    if column != 'Churn':
        df[column] = label_encoder.fit_transform(df[column])

# Codificación de la variable objetivo
df['Churn'] = label_encoder.fit_transform(df['Churn'])

# ------------------------------------------------------------
# Escalado de variables numéricas
# ------------------------------------------------------------

scaler = StandardScaler()

numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']

df[numerical_features] = scaler.fit_transform(df[numerical_features])

# ------------------------------------------------------------
# Separación de variables predictoras y objetivo
# ------------------------------------------------------------

X = df.drop(columns=['Churn'])
y = df['Churn']

# División en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Balanceo de clases con SMOTE
# ------------------------------------------------------------

smote = SMOTE(random_state=42)

# Aplicación de sobremuestreo en el conjunto de entrenamiento
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Distribución de clases después de SMOTE
print("\n Class Distribution after SMOTE: \n")
print(pd.Series(y_train_resampled).value_counts())

# ------------------------------------------------------------
# Entrenamiento modelo Random Forest
# ------------------------------------------------------------

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_resampled, y_train_resampled)

# Predicción Random Forest
y_pred_rf = rf_model.predict(X_test)

# ROC-AUC Random Forest
roc_auc_rf = roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])

# ------------------------------------------------------------
# Entrenamiento modelo XGBoost
# ------------------------------------------------------------

xgb_model = XGBClassifier(eval_metric='logloss', random_state=42)
xgb_model.fit(X_train_resampled, y_train_resampled)

# Predicción XGBoost
y_pred_xgb = xgb_model.predict(X_test)

# ROC-AUC XGBoost
roc_auc_xgb = roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1])

# ------------------------------------------------------------
# Entrenamiento modelo LightGBM
# ------------------------------------------------------------

lgb_model = LGBMClassifier(random_state=42)
lgb_model.fit(X_train_resampled, y_train_resampled)

# Predicción LightGBM
y_pred_lgb = lgb_model.predict(X_test)

# ROC-AUC LightGBM
roc_auc_lgb = roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:, 1])

# ------------------------------------------------------------
# Evaluación de modelos
# ------------------------------------------------------------

print("Random Forest Report:\n", classification_report(y_test, y_pred_rf))
print("XGBoost Report: \n", classification_report(y_test, y_pred_xgb))
print("LightGBM Report: \n", classification_report(y_test, y_pred_lgb))

# ------------------------------------------------------------
# Comparación de ROC-AUC
# ------------------------------------------------------------

print("ROC-AUC Scores: \n")
print(f"Random Forest: {roc_auc_rf:.2f}")
print(f"XGBoost: {roc_auc_xgb:.2f}")
print(f"LightGBM: {roc_auc_lgb:.2f}")