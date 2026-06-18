"""
DOCSTRING:
---------
Pipeline completo de preprocesamiento, validación cruzada y optimización
de hiperparámetros utilizando el dataset Titanic.

Descripción:
Este script realiza un flujo completo de machine learning sobre el dataset Titanic,
incluyendo limpieza de datos, transformación de variables, evaluación de modelos
y búsqueda de hiperparámetros.

Se comparan dos modelos:
- Regresión Logística
- Random Forest Classifier

Además, se realiza optimización de hiperparámetros mediante GridSearchCV
para el modelo Random Forest.

Flujo del proceso:
1. Carga del dataset Titanic.
2. Selección de variables relevantes.
3. Tratamiento de valores nulos (Age y Embarked).
4. Separación de variables predictoras (X) y variable objetivo (y).
5. Preprocesamiento:
   - Estandarización de variables numéricas.
   - Codificación One-Hot de variables categóricas.
6. Transformación del dataset mediante ColumnTransformer.
7. Evaluación de Regresión Logística mediante validación cruzada.
8. Evaluación de Random Forest mediante validación cruzada.
9. Definición de grid de hiperparámetros.
10. Optimización con GridSearchCV para Random Forest.
11. Presentación de mejores parámetros y mejor score.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas y resultados en consola).

Excepciones:
- ValueError: si los datos contienen valores incompatibles con los modelos.
- KeyError: si faltan columnas esperadas en el dataset.
- RuntimeError: si falla el proceso de validación cruzada o búsqueda de hiperparámetros.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# Carga del dataset Titanic desde archivo CSV
url = "titanic.csv"
df = pd.read_csv(url)

# ------------------------------------------------------------
# Selección de variables relevantes para el modelo
# ------------------------------------------------------------

df = df[['Pclass','Sex','Age','Fare','Embarked','Survived']]

# ------------------------------------------------------------
# Tratamiento de valores faltantes
# ------------------------------------------------------------

# Imputación de valores faltantes en Age con la mediana
df.fillna({'Age':df['Age'].median()}, inplace=True)

# Imputación de valores faltantes en Embarked con la moda
df.fillna({'Embarked':df['Embarked'].mode()[0]}, inplace=True)

# ------------------------------------------------------------
# Separación de variables predictoras y objetivo
# ------------------------------------------------------------

X = df.drop(columns=['Survived'])
y = df['Survived']

# ------------------------------------------------------------
# Preprocesamiento de datos (escalado + codificación)
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        # Escalado de variables numéricas
        ('num', StandardScaler(), ['Age', 'Fare']),
        
        # One-Hot Encoding de variables categóricas
        ('cat', OneHotEncoder(), ['Pclass', 'Sex', 'Embarked'])
    ]
)

# Aplicación del preprocesamiento
X_preprocessed = preprocessor.fit_transform(X)

# ------------------------------------------------------------
# Evaluación del modelo: Regresión Logística
# ------------------------------------------------------------

log_model = LogisticRegression()

# Validación cruzada con 5 folds
log_scores = cross_val_score(
    log_model,
    X_preprocessed,
    y,
    cv=5,
    scoring='accuracy'
)

# Resultado promedio de accuracy
print(f"Exactitud de la regresión logística: {log_scores.mean():.2f}")

# ------------------------------------------------------------
# Evaluación del modelo: Random Forest
# ------------------------------------------------------------

rf_model = RandomForestClassifier(random_state=42)

# Validación cruzada con 5 folds
rf_scores = cross_val_score(
    rf_model,
    X_preprocessed,
    y,
    cv=5,
    scoring='accuracy'
)

# Resultado promedio de accuracy
print(f"Random Forest Exactitud: {rf_scores.mean():.2f}")

# ------------------------------------------------------------
# Optimización de hiperparámetros (Grid Search)
# ------------------------------------------------------------

# Definición del espacio de búsqueda de hiperparámetros
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10]
}

# Configuración de GridSearchCV para Random Forest
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1
)

# Entrenamiento del modelo con búsqueda de hiperparámetros
grid_search.fit(X_preprocessed, y)

# ------------------------------------------------------------
# Resultados de optimización
# ------------------------------------------------------------

print(f"Best hyperparameters: {grid_search.best_params_}")
print(f"Best Exactitud: {grid_search.best_score_:.2f}")