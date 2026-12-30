import numpy as np
from tensor import Tensor


class Linear:

    def __init__(self, nin, nout):
        limit = np.sqrt(6 / (nin + nout))

        self.W = Tensor(
            np.random.uniform(-limit, limit, (nin, nout))
        )

        self.b = Tensor(np.zeros(nout))

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


class TensorMLP:

    def __init__(self, nin, nouts):
        sizes = [nin] + nouts

        self.layers = [
            Linear(sizes[i], sizes[i + 1])
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x).tanh()

        return x

    def parameters(self):
        params = []

        for layer in self.layers:
            params.extend(layer.parameters())

        return params