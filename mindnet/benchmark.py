import numpy as np
import time

from tensor import Tensor
from tensor_nn import TensorMLP
from optim import SGD, Adam


def benchmark(optimizer_class, lr, epochs=1000):

    np.random.seed(42)

    X = Tensor([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    Y = Tensor([
        [-1],
        [1],
        [1],
        [-1]
    ])

    model = TensorMLP(2, [4, 1])

    optimizer = optimizer_class(
        model.parameters(), lr=lr
    )

    start = time.perf_counter()

    for epoch in range(epochs):

        predictions = model(X)

        error = predictions - Y
        loss = (error * error).mean()

        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - start

    predictions = model(X)
    error = predictions - Y
    final_loss = (error * error).mean()

    print("Optimizer:", optimizer_class.__name__)
    print("Learning rate:", lr)
    print("Final loss:", final_loss.data)
    print("Training time:", elapsed, "seconds")
    print("Predictions:", predictions.data)
    print("-" * 40)


for lr in [0.001, 0.01, 0.1, 0.5]:
    benchmark(SGD, lr=lr)
    benchmark(Adam, lr=lr)