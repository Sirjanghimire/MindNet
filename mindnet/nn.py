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

neuron = Neuron(3)

x = [Value(2), Value(3), Value(4)]

output = neuron(x)

print("Output:", output.data)

output.backward()

for p in neuron.parameters():
    print("Parameter:", p.data, "Gradient:", p.grad)