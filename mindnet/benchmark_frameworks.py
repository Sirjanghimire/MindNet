import numpy as np
import torch
import time
from statistics import median

from tensor import Tensor
from tensor_nn import TensorMLP
from optim import SGD

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y = [[-1], [1], [1], [-1]]

torch.set_num_threads(1)

epochs = 1000
lr = 0.1


def benchmark_mindnet():

    np.random.seed(42)

    x = Tensor(X)
    y = Tensor(Y)

    model = TensorMLP(2, [4, 1])
    optimizer = SGD(model.parameters(), lr=lr)

    start = time.perf_counter()

    for _ in range(epochs):

        error = model(x) - y
        loss = (error * error).mean()

        loss.backward()
        optimizer.step()

    return time.perf_counter() - start


def benchmark_pytorch():

    np.random.seed(42)

    reference = TensorMLP(2, [4, 1])

    params = [
        torch.tensor(
            p.data.copy(),
            dtype=torch.float64,
            requires_grad=True
        )
        for p in reference.parameters()
    ]

    x = torch.tensor(X, dtype=torch.float64)
    y = torch.tensor(Y, dtype=torch.float64)

    optimizer = torch.optim.SGD(params, lr=lr)

    start = time.perf_counter()

    for _ in range(epochs):

        optimizer.zero_grad()

        prediction = x

        for i in range(0, len(params), 2):

            prediction = (
                prediction @ params[i] + params[i + 1]
            ).tanh()

        loss = ((prediction - y)**2).mean()

        loss.backward()
        optimizer.step()

    return time.perf_counter() - start


# Warm-up runs
benchmark_mindnet()
benchmark_pytorch()

# Repeat each benchmark three times
mindnet_time = median([
    benchmark_mindnet() for _ in range(3)
])

pytorch_time = median([
    benchmark_pytorch() for _ in range(3)
])

print("MindNet time:", mindnet_time)
print("PyTorch time:", pytorch_time)
print("MindNet / PyTorch runtime:", mindnet_time / pytorch_time)