"""
DOCSTRING:
---------
Implementación y comparación de funciones de pérdida (loss functions)
utilizadas en aprendizaje automático, junto con sus gradientes y visualización.

Descripción:
Este script define dos funciones de pérdida fundamentales en machine learning:
- Error Cuadrático Medio (MSE)
- Entropía Cruzada Binaria (Binary Cross-Entropy, BCE)

Además, calcula sus derivadas (gradientes) y visualiza su comportamiento
en función de las predicciones del modelo.

Flujo del proceso:
1. Definición de función de pérdida MSE.
2. Definición de función de pérdida Binary Cross-Entropy (BCE).
3. Cálculo de pérdidas usando datos de ejemplo.
4. Definición de gradiente de MSE.
5. Definición de gradiente de BCE.
6. Cálculo de gradientes para valores de ejemplo.
7. Definición de rango de predicciones.
8. Cálculo de valores de pérdida para cada función.
9. Visualización comparativa de ambas funciones de pérdida.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime resultados y genera gráficos).

Excepciones:
- RuntimeWarning: puede ocurrir en log() si no se aplican límites numéricos (clipping).
- FloatingPointError: en casos extremos de inestabilidad numérica.
"""

import numpy as np

# ------------------------------------------------------------
# Función de pérdida: Error cuadrático medio (MSE)
# ------------------------------------------------------------

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# ------------------------------------------------------------
# Función de pérdida: Binary Cross-Entropy (BCE)
# ------------------------------------------------------------

def binary_cross_entropy_loss(y_true, y_pred):
    # Clipping para estabilidad numérica
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

# ------------------------------------------------------------
# Datos de ejemplo
# ------------------------------------------------------------

y_true = np.array([1, 0, 1, 1])
y_pred = np.array([0.9, 0.2, 0.8, 0.7])

# Cálculo de pérdidas
mse = mse_loss(y_true, y_pred)
bce = binary_cross_entropy_loss(y_true, y_pred)

print(f"MSE LOSS: {mse:.4f}")
print(f"Binary Cross-Entropy LOSS: {bce:.4f}")

# ------------------------------------------------------------
# Gradiente de MSE
# ------------------------------------------------------------

def mse_gradient(y_true, y_pred):
    return 2 * (y_pred - y_true) / len(y_true)

# ------------------------------------------------------------
# Gradiente de BCE
# ------------------------------------------------------------

def bce_gradient(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return (y_pred - y_true) / (y_pred * (1 - y_pred))

# Cálculo de gradientes
grad_mse = mse_gradient(y_true, y_pred)
grad_bce = bce_gradient(y_true, y_pred)

print(f"MSE Gradientes: {grad_mse}")
print(f"BCE Gradientes: {grad_bce}")

# ------------------------------------------------------------
# Visualización de funciones de pérdida
# ------------------------------------------------------------

import matplotlib.pyplot as plt

# Rango de predicciones posibles
predictions = np.linspace(0, 1, 100)

# Etiqueta verdadera fija
true_label = 1

# Cálculo de pérdidas MSE para cada predicción
mse_losses = [
    (true_label - p)**2 for p in predictions
]

# Cálculo de pérdidas BCE para cada predicción
bce_losses = [
    -true_label * np.log(max(p, 1e-15)) -
    (1 - true_label) * np.log(max(1 - p, 1e-15))
    for p in predictions
]

# ------------------------------------------------------------
# Gráfico comparativo de funciones de pérdida
# ------------------------------------------------------------

plt.figure(figsize=(10,6))

plt.plot(predictions, mse_losses, label="MSE Loss")
plt.plot(predictions, bce_losses, label="Binary Cross-Entropy Loss")

plt.title('Loss Functions Comparison')
plt.xlabel('Prediction')
plt.ylabel('Loss')
plt.legend()
plt.grid()

plt.show()