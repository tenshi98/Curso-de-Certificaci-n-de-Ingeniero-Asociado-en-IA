"""
DOCSTRING:
---------
Implementación comparativa de regresión lineal utilizando tres enfoques:
1. Descenso de gradiente manual con NumPy
2. Entrenamiento con TensorFlow (tf.Module + SGD)
3. Entrenamiento con PyTorch (nn.Module + Adam)

Descripción:
Este script genera un dataset sintético con relación lineal y ruido gaussiano,
y entrena modelos de regresión lineal usando tres implementaciones distintas:

- Implementación manual del algoritmo de Gradient Descent.
- Implementación en TensorFlow utilizando diferenciación automática.
- Implementación en PyTorch utilizando módulos y optimizadores estándar.

Flujo del proceso:
1. Generación de datos sintéticos con relación lineal.
2. (Opcional) Visualización del dataset.
3. Implementación de regresión lineal con descenso de gradiente manual.
4. Cálculo iterativo de parámetros theta.
5. Definición del modelo en TensorFlow (tf.Module).
6. Definición de función de pérdida MSE en TensorFlow.
7. Entrenamiento del modelo TensorFlow con SGD (comentado).
8. Definición del modelo en PyTorch (nn.Module).
9. Definición de función de pérdida y optimizador en PyTorch.
10. Entrenamiento del modelo PyTorch con Adam.
11. Monitoreo del error durante el entrenamiento.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime parámetros y pérdidas durante entrenamiento).

Excepciones:
- ValueError: si las dimensiones de los tensores no coinciden.
- RuntimeError: si los grafos de TensorFlow o PyTorch fallan en ejecución.
"""

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Generación de dataset sintético lineal
# ------------------------------------------------------------

np.random.seed(42)

# Variable independiente
X = 2 * np.random.rand(100, 1)

# Variable dependiente con ruido
y = 4 + 3 * X + np.random.randn(100, 1)

# ------------------------------------------------------------
# Descenso de gradiente manual (NumPy)
# ------------------------------------------------------------

# Número de muestras
m = 100

# Inicialización de parámetros (theta)
theta = np.random.rand(2, 1)

# Tasa de aprendizaje
learning_rate = 0.1

# Número de iteraciones
iterations = 1000

# Matriz de diseño con término de bias
X_b = np.c_[np.ones((m, 1)), X]

# ------------------------------------------------------------
# Optimización con Gradient Descent
# ------------------------------------------------------------

for iteration in range(iterations):

    # Cálculo del gradiente de la función de costo MSE
    gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
    
    # Actualización de parámetros
    theta -= learning_rate * gradients

# Resultado final del modelo
print("Parámetros optimizados (Theta): \n ", theta)

# ------------------------------------------------------------
# Implementación con TensorFlow
# ------------------------------------------------------------

import tensorflow as tf

# Conversión de datos a tensores
X_tensor = tf.constant(X, dtype=tf.float32)
y_tensor = tf.constant(y, dtype=tf.float32)

# ------------------------------------------------------------
# Definición del modelo lineal en TensorFlow
# ------------------------------------------------------------

class LinearModel(tf.Module):

    def __init__(self):
        # Inicialización de pesos y bias
        self.weights = tf.Variable(tf.random.normal([1]))
        self.bias = tf.Variable(tf.random.normal([1]))

    def __call__(self, X):
        # Predicción del modelo: y = wX + b
        return self.weights * X + self.bias

# ------------------------------------------------------------
# Función de pérdida (MSE)
# ------------------------------------------------------------

def mse_loss(y_true, y_predict):
    return tf.reduce_mean(tf.square(y_true - y_predict))

# ------------------------------------------------------------
# Inicialización del modelo y optimizador
# ------------------------------------------------------------

model = LinearModel()
optimizer = tf.optimizers.SGD(learning_rate=0.1)

# ------------------------------------------------------------
# Entrenamiento TensorFlow (comentado en código original)
# ------------------------------------------------------------

# for epoch in range(100):
#     with tf.GradientTape() as tape:
#         y_pred = model(X_tensor)
#         loss = mse_loss(y_tensor, y_pred)
#     gradients = tape.gradient(loss, [model.weights, model.bias])
#     optimizer.apply_gradients(zip(gradients, [model.weights, model.bias]))
#     if epoch % 10 == 0:
#         print(f"Epoch {epoch}, Loss: {loss.numpy():.4f}")

# ------------------------------------------------------------
# Implementación con PyTorch
# ------------------------------------------------------------

import torch
import torch.nn as nn
import torch.optim as optim

# Conversión de datos a tensores PyTorch
X_torch = torch.tensor(X, dtype=torch.float32)
y_torch = torch.tensor(y, dtype=torch.float32)

# ------------------------------------------------------------
# Definición del modelo lineal en PyTorch
# ------------------------------------------------------------

class LinearModelTorch(nn.Module):

    def __init__(self):
        super(LinearModelTorch, self).__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

# Instanciación del modelo
model_torch = LinearModelTorch()

# ------------------------------------------------------------
# Función de pérdida y optimizador
# ------------------------------------------------------------

criterion = nn.MSELoss()

optimizer = optim.Adam(model_torch.parameters(), lr=0.1)

# ------------------------------------------------------------
# Entrenamiento del modelo PyTorch
# ------------------------------------------------------------

for epoch in range(100):

    # Reinicio de gradientes
    optimizer.zero_grad()

    # Forward pass
    outputs = model_torch(X_torch)

    # Cálculo de pérdida
    loss = criterion(outputs, y_torch)

    # Backpropagation
    loss.backward()

    # Actualización de parámetros
    optimizer.step()

    # Monitoreo del entrenamiento
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")