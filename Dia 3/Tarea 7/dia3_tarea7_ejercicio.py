"""
DOCSTRING:
---------
Clasificación de imágenes del dataset CIFAR-10 utilizando redes neuronales convolucionales (CNN)
en TensorFlow/Keras, con comparación entre un modelo base y un modelo mejorado.

Descripción:
Este script entrena dos modelos CNN sobre el dataset CIFAR-10:
- Un modelo baseline (arquitectura estándar CNN).
- Un modelo mejorado con mayor profundidad y capacidad.

Se incluyen etapas de preprocesamiento, entrenamiento, evaluación y visualización
de métricas de rendimiento (accuracy y loss).

Flujo del proceso:
1. Carga del dataset CIFAR-10 desde Keras.
2. Normalización de imágenes a rango [0,1].
3. One-hot encoding de etiquetas.
4. Definición del modelo CNN baseline.
5. Compilación y entrenamiento del modelo baseline.
6. Evaluación del modelo baseline.
7. Definición del modelo CNN mejorado.
8. Compilación con optimizador Adam.
9. Entrenamiento del modelo mejorado.
10. Evaluación del modelo mejorado.
11. Visualización de accuracy por época.
12. Visualización de loss por época.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas y genera gráficos de entrenamiento).

Excepciones:
- RuntimeError: si el dataset CIFAR-10 no puede descargarse.
- ValueError: si las dimensiones de entrada no coinciden con la red CNN.
- KeyError: si las métricas de entrenamiento no existen en el historial.
"""

import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Carga del dataset CIFAR-10
# ------------------------------------------------------------

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# ------------------------------------------------------------
# Preprocesamiento de datos
# ------------------------------------------------------------

# Normalización de píxeles a rango [0,1]
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# One-hot encoding de etiquetas
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print(f"Training data shape: {X_train.shape}, {y_train.shape}")
print(f"Testing data shape: {X_test.shape}, {y_test.shape}")

# ------------------------------------------------------------
# Modelo CNN baseline
# ------------------------------------------------------------

model = Sequential([
    # Capa convolucional inicial
    Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),

    # Reducción de dimensionalidad
    MaxPooling2D((2, 2)),

    # Segunda capa convolucional
    Conv2D(64, (3, 3), activation='relu'),

    MaxPooling2D((2, 2)),

    # Aplanado
    Flatten(),

    # Capa fully connected
    Dense(128, activation='relu'),

    # Regularización
    Dropout(0.5),

    # Capa de salida
    Dense(10, activation='softmax')
])

# ------------------------------------------------------------
# Compilación del modelo baseline
# ------------------------------------------------------------

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Resumen del modelo
model.summary()

# ------------------------------------------------------------
# Entrenamiento modelo baseline
# ------------------------------------------------------------

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    verbose=1
)

# ------------------------------------------------------------
# Evaluación modelo baseline
# ------------------------------------------------------------

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"Baseline Model Test Exactitud: {accuracy:.4f}")

# ------------------------------------------------------------
# Modelo CNN mejorado
# ------------------------------------------------------------

improved_model = Sequential([
    # Mayor capacidad de extracción de features
    Conv2D(64, (5, 5), activation='relu', input_shape=(32, 32, 3)),

    MaxPooling2D((2, 2)),

    Conv2D(128, (5, 5), activation='relu'),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(256, activation='relu'),

    Dropout(0.5),

    Dense(10, activation='softmax')
])

# ------------------------------------------------------------
# Compilación modelo mejorado
# ------------------------------------------------------------

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

improved_model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ------------------------------------------------------------
# Entrenamiento modelo mejorado
# ------------------------------------------------------------

improved_history = improved_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=64,
    verbose=1
)

# ------------------------------------------------------------
# Evaluación modelo mejorado
# ------------------------------------------------------------

improved_loss, improved_accuracy = improved_model.evaluate(X_test, y_test, verbose=0)

print(f"Improved Model Test Exactitud: {improved_accuracy:.4f}")

# ------------------------------------------------------------
# Visualización de métricas de entrenamiento
# ------------------------------------------------------------

# Accuracy
plt.plot(improved_history.history['accuracy'], label="Training Accuracy")
plt.plot(improved_history.history['val_accuracy'], label="Validation Accuracy")
plt.title('Accuracy Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Loss
plt.plot(improved_history.history['loss'], label="Training Loss")
plt.plot(improved_history.history['val_loss'], label="Validation Loss")
plt.title('Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()