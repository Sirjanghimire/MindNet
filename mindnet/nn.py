import random
from engine import Value


class Neuron:

    def __init__(self, nin):
        self.w = [
            Value(random.uniform(-1, 1))
            for _ in range(nin)
        ]

        self.b = Value(0.0)

    def __call__(self, x):
        z = self.b

        for wi, xi in zip(self.w, x):
            z = z + wi * xi

        return z.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:

    def __init__(self, nin, nout):
        self.neurons = [
            Neuron(nin) for _ in range(nout)
        ]

    def __call__(self, x):
        outputs = []

        for neuron in self.neurons:
            outputs.append(neuron(x))

        return outputs

    def parameters(self):
        params = []

        for neuron in self.neurons:
            params.extend(neuron.parameters())

        return params
layer = Layer(3, 4)

x = [Value(2), Value(3), Value(4)]

outputs = layer(x)

for output in outputs:
    print(output.data)

print("Total parameters:", len(layer.parameters()))