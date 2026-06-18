"""
DOCSTRING:
---------
Clasificación de dígitos MNIST utilizando una red neuronal convolucional (CNN)
con TensorFlow/Keras, incluyendo entrenamiento, evaluación y persistencia del modelo.

Descripción:
Este script construye y entrena un modelo de red neuronal convolucional (CNN)
para la clasificación de dígitos escritos a mano utilizando el dataset MNIST.
Incluye preprocesamiento de datos, construcción del modelo, entrenamiento,
evaluación y guardado/carga del modelo entrenado.

Flujo del proceso:
1. Carga del dataset MNIST desde Keras.
2. Reescalado y normalización de imágenes.
3. Reformateo de datos a formato compatible con CNN (28x28x1).
4. One-hot encoding de las etiquetas.
5. Definición del modelo CNN con Keras Sequential.
6. Compilación del modelo con optimizador Adam.
7. Entrenamiento del modelo con validación.
8. Evaluación del modelo en datos de prueba.
9. Guardado del modelo entrenado en disco.
10. Carga del modelo guardado.
11. Evaluación del modelo cargado para verificación.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime métricas de entrenamiento y evaluación).

Excepciones:
- RuntimeError: si el dataset MNIST no se puede descargar.
- ValueError: si la forma de los datos no coincide con la entrada del modelo.
- OSError: si falla el guardado o carga del modelo.
"""

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout

# ------------------------------------------------------------
# Carga del dataset MNIST
# ------------------------------------------------------------

(X_train, y_train), (X_test, y_test) = mnist.load_data()

# ------------------------------------------------------------
# Preprocesamiento de datos
# ------------------------------------------------------------

# Normalización y reshape para CNN (28x28x1)
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# One-hot encoding de etiquetas
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print(f"Training Data Shape: {X_train.shape}")
print(f"Test Data Shape: {X_test.shape}")

# ------------------------------------------------------------
# Construcción del modelo CNN
# ------------------------------------------------------------

model = Sequential([
    # Capa convolucional inicial
    Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),

    # Reducción de dimensionalidad
    MaxPooling2D(2, 2),

    # Aplanado para capas densas
    Flatten(),

    # Capa fully connected
    Dense(128, activation="relu"),

    # Regularización para evitar overfitting
    Dropout(0.5),

    # Capa de salida con 10 clases
    Dense(10, activation="softmax")
])

# ------------------------------------------------------------
# Resumen del modelo
# ------------------------------------------------------------

model.summary()

# ------------------------------------------------------------
# Compilación del modelo
# ------------------------------------------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=['accuracy']
)

# ------------------------------------------------------------
# Entrenamiento del modelo
# ------------------------------------------------------------

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# ------------------------------------------------------------
# Evaluación del modelo
# ------------------------------------------------------------

test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Exactitud: {test_accuracy:.4f}")

# ------------------------------------------------------------
# Guardado del modelo entrenado
# ------------------------------------------------------------

model.save('mnist_classifier.h5')

# ------------------------------------------------------------
# Carga del modelo guardado
# ------------------------------------------------------------

from tensorflow.keras.models import load_model

loaded_model = load_model('mnist_classifier.h5')

# ------------------------------------------------------------
# Evaluación del modelo cargado
# ------------------------------------------------------------

loss, accuracy = loaded_model.evaluate(X_test, y_test)
print(f"Loaded model Exactitud: {accuracy:.4f}")