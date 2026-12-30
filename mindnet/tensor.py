import numpy as np


class Tensor:

    def __init__(self, data, parents=()):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)

        self.parents = parents
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor({self.data})"

    @property
    def shape(self):
        return self.data.shape

    @staticmethod
    def _unbroadcast(grad, shape):

        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)

        for axis, size in enumerate(shape):
            if size == 1:
                grad = grad.sum(axis=axis, keepdims=True)

        return grad

    def __add__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data + other.data,
            (self, other)
        )

        def _backward():
            self.grad += self._unbroadcast(
                out.grad, self.shape
            )

            other.grad += self._unbroadcast(
                out.grad, other.shape
            )

        out._backward = _backward
        return out

    def __mul__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data * other.data,
            (self, other)
        )

        def _backward():
            self.grad += self._unbroadcast(
                other.data * out.grad, self.shape
            )

            other.grad += self._unbroadcast(
                self.data * out.grad, other.shape
            )

        out._backward = _backward
        return out

    def __sub__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        return self + other * (-1)

    def __matmul__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("Currently only 2D matrices are supported")

        out = Tensor(
            self.data @ other.data,
            (self, other)
        )

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def tanh(self):

        t = np.tanh(self.data)
        out = Tensor(t, (self,))

        def _backward():
            self.grad += out.grad * (1 - t ** 2)

        out._backward = _backward
        return out

    def sum(self):

        out = Tensor(self.data.sum(), (self,))

        def _backward():
            self.grad += np.ones_like(self.data) * out.grad

        out._backward = _backward
        return out

    def mean(self):
        return self.sum() * (1 / self.data.size)

    def backward(self):

        if self.data.size != 1:
            raise ValueError("Backward requires a scalar output")

        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)

                for parent in node.parents:
                    build_topo(parent)

                topo.append(node)

        build_topo(self)

        for node in topo:
            node.grad = np.zeros_like(node.data)

        self.grad = np.ones_like(self.data)

        for node in reversed(topo):
            node._backward()