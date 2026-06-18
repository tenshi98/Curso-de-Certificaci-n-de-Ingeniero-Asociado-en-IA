"""
DOCSTRING:
---------
Clasificación binaria utilizando regresión logística sobre el dataset Iris,
incluyendo evaluación mediante matriz de confusión y métricas de clasificación.

Descripción:
Este script transforma el dataset Iris en un problema de clasificación binaria,
donde la clase positiva corresponde a la clase 0 del dataset original, y el resto
de clases se agrupan como clase negativa.

Posteriormente, entrena un modelo de regresión logística y evalúa su rendimiento
utilizando:
- Matriz de confusión
- Reporte de clasificación (precision, recall, f1-score)

Flujo del proceso:
1. Carga del dataset Iris desde sklearn.
2. Transformación del problema multiclase a binario.
3. División del dataset en entrenamiento y prueba.
4. Entrenamiento de un modelo de regresión logística.
5. Predicción sobre el conjunto de prueba.
6. Cálculo de matriz de confusión.
7. Visualización de la matriz de confusión.
8. Generación de métricas de clasificación.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas y muestra gráfico).

Excepciones:
- ValueError: si los datos no son compatibles con el modelo de regresión logística.
- NotFittedError: si el modelo no ha sido entrenado antes de predecir.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Carga del dataset Iris desde sklearn
data = load_iris()

# Separación de variables predictoras
X = data.data

# Transformación del problema a clasificación binaria:
# Clase 1 -> clase original 0
# Clase 0 -> resto de clases
y = (data.target == 0).astype(int)

# ------------------------------------------------------------
# División del dataset en entrenamiento y prueba
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# Entrenamiento del modelo de regresión logística
# ------------------------------------------------------------

model = LogisticRegression()
model.fit(X_train, y_train)

# ------------------------------------------------------------
# Predicción sobre el conjunto de prueba
# ------------------------------------------------------------

y_predict = model.predict(X_test)

# ------------------------------------------------------------
# Cálculo de matriz de confusión
# ------------------------------------------------------------

cm = confusion_matrix(y_test, y_predict)

# Visualización de la matriz de confusión
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Class 0", "Class 0"]
)

disp.plot(cmap="Blues")
plt.title("Matriz de confusión")
plt.show()

# ------------------------------------------------------------
# Métricas de evaluación del modelo
# ------------------------------------------------------------

print("\n Informe de clasificación: ")

# Reporte de precision, recall y f1-score
print(classification_report(y_test, y_predict))