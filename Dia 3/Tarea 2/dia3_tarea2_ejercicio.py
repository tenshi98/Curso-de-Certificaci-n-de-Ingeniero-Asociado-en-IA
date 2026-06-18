"""
DOCSTRING:
---------
Implementación de funciones de activación y simulación de un forward pass
en una red neuronal simple, junto con visualización de funciones de activación.

Descripción:
Este script define varias funciones de activación comúnmente utilizadas en redes neuronales
(sigmoid, tanh, ReLU y softmax) y simula un paso hacia adelante (forward pass)
en una red neuronal simple utilizando operaciones matriciales.

Además, se visualizan las funciones de activación en un rango continuo de valores.

Flujo del proceso:
1. Definición de funciones de activación:
   - Sigmoid
   - Tanh
   - ReLU
   - Softmax
2. Implementación de función de forward pass.
3. Definición de entradas, pesos y sesgos.
4. Ejecución del forward pass con cada función de activación.
5. Impresión de resultados.
6. Generación de rango de valores de entrada.
7. Visualización de funciones de activación mediante matplotlib.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime resultados y genera gráficos).

Excepciones:
- OverflowError: puede ocurrir en exp() si los valores son extremadamente grandes.
- ValueError: si las dimensiones de matrices no son compatibles en el producto punto.
"""

import numpy as np

# ------------------------------------------------------------
# Funciones de activación
# ------------------------------------------------------------

# Función Sigmoid: comprime valores entre 0 y 1
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Función Tanh: comprime valores entre -1 y 1
def tanh(z):
    return np.tanh(z)

# Función ReLU: elimina valores negativos
def relu(z):
    return np.maximum(0, z)

# Función Softmax: normalización probabilística
def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / exp_z.sum(axis=0, keepdims=True)

# ------------------------------------------------------------
# Forward pass de red neuronal simple
# ------------------------------------------------------------

def forward_pass(X, weights, biases, activation_function):
    # Cálculo lineal: z = W·X + b
    z = np.dot(weights, X) + biases
    
    # Aplicación de función de activación
    a = activation_function(z)
    
    return a

# ------------------------------------------------------------
# Datos de ejemplo para forward pass
# ------------------------------------------------------------

# Vector de entrada (features)
X = np.array([[0.5], [0.8]])

# Matriz de pesos
weights = np.array([[0.2, 0.4], [0.6, 0.1]])

# Vector de sesgos
biases = np.array([[0.1], [0.2]])

# Diccionario de funciones de activación
activations = {
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "Softmax": softmax
}

# ------------------------------------------------------------
# Ejecución del forward pass con diferentes activaciones
# ------------------------------------------------------------

for name, func in activations.items():
    output = forward_pass(X, weights, biases, func)
    print(f"{name} Activation Output:\n{output}\n")

# ------------------------------------------------------------
# Visualización de funciones de activación
# ------------------------------------------------------------

import matplotlib.pyplot as plt

# Rango de valores de entrada
z = np.linspace(-10, 10, 100)

plt.figure(figsize=(12, 8))

# Curvas de activación
plt.plot(z, sigmoid(z), label="Sigmoid")
plt.plot(z, tanh(z), label="Tanh")
plt.plot(z, relu(z), label="ReLU")
plt.plot(z, softmax(z), label="Softmax")

plt.title("Activation Functions")
plt.xlabel('Input (z)')
plt.ylabel('Output')
plt.legend()
plt.grid(True)

# Mostrar gráfico final
plt.show()