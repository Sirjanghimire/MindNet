import random
from engine import Value
from nn import MLP

random.seed(42)

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y = [-1, 1, 1, -1]

model = MLP(2, [4, 1])

lr = 0.1
epochs = 1000

for epoch in range(epochs):

    # Forward propagation
    predictions = []

    for x in X:
        inputs = [Value(i) for i in x]
        prediction = model(inputs)[0]
        predictions.append(prediction)

    # Mean squared error
    loss = Value(0.0)

    for prediction, target in zip(predictions, Y):
        loss = loss + (prediction - Value(target)) ** 2

    loss = loss * Value(1 / len(Y))

    # Backpropagation
    loss.backward()

    # Gradient descent
    for p in model.parameters():
        p.data -= lr * p.grad

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, Loss: {loss.data:.6f}")


# Evaluate the trained network
print("\nFinal predictions:")

for x, y in zip(X, Y):
    prediction = model([Value(i) for i in x])[0]

    print(f"Input: {x}, Target: {y}, Prediction: {prediction.data:.4f}")