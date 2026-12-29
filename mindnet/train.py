import random

from engine import Value
from nn import MLP
from losses import mse_loss
from optim import SGD, Adam

random.seed(42)

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y = [-1, 1, 1, -1]

model = MLP(2, [4, 1])

optimizer = Adam(model.parameters(), lr=0.01)

epochs = 1000

for epoch in range(epochs):

    predictions = [
        model([Value(i) for i in x])[0]
        for x in X
    ]

    loss = mse_loss(predictions, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, Loss: {loss.data:.6f}")


print("\nFinal predictions:")

for x, y in zip(X, Y):
    prediction = model([Value(i) for i in x])[0]

    print(f"Input: {x}, Target: {y}, Prediction: {prediction.data:.4f}")