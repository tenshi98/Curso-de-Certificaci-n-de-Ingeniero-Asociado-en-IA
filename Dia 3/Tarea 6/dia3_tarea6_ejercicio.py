"""
DOCSTRING:
---------
Clasificación de dígitos MNIST utilizando una red neuronal completamente conectada
en PyTorch, incluyendo entrenamiento, evaluación y persistencia del modelo.

Descripción:
Este script implementa un pipeline completo de aprendizaje profundo en PyTorch
para la clasificación de dígitos del dataset MNIST. Incluye carga de datos,
definición del modelo, entrenamiento, evaluación y guardado/carga de pesos.

Flujo del proceso:
1. Definición de transformaciones para normalización de imágenes.
2. Descarga y carga del dataset MNIST (train y test).
3. Creación de DataLoaders para batching y shuffling.
4. Definición de una red neuronal fully connected (MLP).
5. Inicialización del modelo.
6. Definición de función de pérdida (CrossEntropyLoss).
7. Definición del optimizador (Adam).
8. Entrenamiento del modelo mediante loop de entrenamiento.
9. Evaluación del modelo en conjunto de prueba.
10. Guardado del estado del modelo.
11. Recarga del modelo desde disco.
12. Evaluación del modelo recargado.

Parámetros:
No recibe parámetros (script ejecutable directamente).

Retorno:
No retorna valores (solo imprime pérdidas y exactitud del modelo).

Excepciones:
- RuntimeError: si falla la descarga del dataset MNIST.
- ValueError: si las dimensiones de entrada no coinciden con la red.
- OSError: si falla la carga o guardado del modelo.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------
# Transformaciones de preprocesamiento
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ------------------------------------------------------------
# Carga del dataset MNIST
# ------------------------------------------------------------

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    transform=transform,
    download=True
)

# ------------------------------------------------------------
# DataLoaders para entrenamiento y prueba
# ------------------------------------------------------------

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

print(f"Training Data Size: {len(train_dataset)}")
print(f"Test Data Size: {len(test_dataset)}")

# ------------------------------------------------------------
# Definición de la red neuronal (MLP)
# ------------------------------------------------------------

class NeuralNetwork(nn.Module):

    def __init__(self):
        super(NeuralNetwork, self).__init__()

        # Aplanado de imagen 28x28
        self.flatten = nn.Flatten()

        # Capa fully connected 1
        self.fc1 = nn.Linear(28 * 28, 128)

        # Capa fully connected 2
        self.fc2 = nn.Linear(128, 64)

        # Capa de salida (10 clases)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):

        # Aplanamiento de entrada
        x = self.flatten(x)

        # Forward pass con activación ReLU
        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))

        # Capa de salida sin activación (CrossEntropyLoss aplica softmax internamente)
        x = self.fc3(x)

        return x

# ------------------------------------------------------------
# Inicialización del modelo
# ------------------------------------------------------------

model = NeuralNetwork()

print(model)

# ------------------------------------------------------------
# Definición de función de pérdida y optimizador
# ------------------------------------------------------------

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ------------------------------------------------------------
# Función de entrenamiento
# ------------------------------------------------------------

def train_model(model, train_loader, criterion, optimizer, epochs=5):

    model.train()

    for epoch in range(epochs):

        running_loss = 0.0

        for images, labels in train_loader:

            # Reinicio de gradientes
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Cálculo de pérdida
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Actualización de parámetros
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")

# Ejecución del entrenamiento
train_model(model, train_loader, criterion, optimizer)

# ------------------------------------------------------------
# Función de evaluación
# ------------------------------------------------------------

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    print(f"Test Exactitud: {100 * correct/total:.2f}%")

# Evaluación del modelo entrenado
evaluate_model(model, test_loader)

# ------------------------------------------------------------
# Guardado del modelo
# ------------------------------------------------------------

torch.save(model.state_dict(), 'mnist_model.pth')

# ------------------------------------------------------------
# Carga del modelo guardado
# ------------------------------------------------------------

loaded_model = NeuralNetwork()

loaded_model.load_state_dict(torch.load('mnist_model.pth'))

# Evaluación del modelo recargado
evaluate_model(loaded_model, test_loader)

# ------------------------------------------------------------
# Ejemplo de reentrenamiento con learning rate ajustado (comentado)
# ------------------------------------------------------------

# optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
# train_model(model, train_loader, criterion, optimizer)
# evaluate_model(model, test_loader)