"""
DOCSTRING:
---------
Comparación básica de datasets de visión por computador (MNIST y CIFAR-10)
y definición de capas simples en TensorFlow y PyTorch.

Descripción:
Este script carga dos datasets clásicos de visión por computador (MNIST y CIFAR-10)
y muestra información básica sobre sus dimensiones. Además, se crean ejemplos simples
de capas neuronales en TensorFlow y PyTorch para ilustrar equivalencias básicas
entre frameworks.

Finalmente, se visualizan muestras de ambos datasets utilizando matplotlib.

Flujo del proceso:
1. Carga del dataset MNIST desde TensorFlow/Keras.
2. Carga del dataset CIFAR-10 desde TensorFlow/Keras.
3. Impresión de dimensiones de entrenamiento y prueba.
4. Definición de una capa Dense en TensorFlow.
5. Definición de una capa Linear en PyTorch.
6. Visualización de una imagen de MNIST con su etiqueta.
7. Visualización de una imagen de CIFAR-10 con su etiqueta.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime información y muestra imágenes).

Excepciones:
- RuntimeError: si los datasets no pueden descargarse correctamente.
- ImportError: si TensorFlow o PyTorch no están instalados.
- IndexError: si los índices de imágenes no son válidos.
"""

from tensorflow.keras.datasets import mnist, cifar10
import tensorflow as tf
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Carga del dataset MNIST (dígitos escritos a mano)
# ------------------------------------------------------------

(X_train_mnist, y_train_mnist), (X_test_mnist, y_test_mnist) = mnist.load_data()

print(
    f"MNIST Conjunto de datos: Train - {X_train_mnist.shape}, "
    f"Test - {X_test_mnist.shape}"
)

# ------------------------------------------------------------
# Carga del dataset CIFAR-10 (imágenes en color de objetos)
# ------------------------------------------------------------

(X_train_cifar, y_train_cifar), (X_test_cifar, y_test_cifar) = cifar10.load_data()

print(
    f"CIFAR-10 Conjunto de datos: Train - {X_train_cifar.shape}, "
    f"Test - {X_test_cifar.shape}"
)

# ------------------------------------------------------------
# Ejemplo de capa en TensorFlow
# ------------------------------------------------------------

layer = tf.keras.layers.Dense(units=10, activation='relu')

print(f"TensorFlow Layer: {layer}")

# ------------------------------------------------------------
# Ejemplo de capa en PyTorch
# ------------------------------------------------------------

layer = nn.Linear(in_features=10, out_features=5)

print(f"Pytorch Layer: {layer}")

# ------------------------------------------------------------
# Visualización de muestra MNIST
# ------------------------------------------------------------

plt.imshow(X_train_mnist[0], cmap='gray')

# Título con etiqueta correspondiente
plt.title(f"MNIST Label: {y_train_mnist[0]}")

plt.show()

# ------------------------------------------------------------
# Visualización de muestra CIFAR-10
# ------------------------------------------------------------

plt.imshow(X_train_cifar[0])

# Título con etiqueta correspondiente
plt.title(f"CIFAR-10 Label: {y_train_cifar[0]}")

plt.show()