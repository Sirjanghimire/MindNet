import numpy as np

from tensor import Tensor
from tensor_nn import TensorMLP
from optim import Adam

np.random.seed(42)

X = Tensor([[0, 0],
            [0, 1],
            [1, 0],
            [1, 1]])

Y = Tensor([[-1], [1], [1], [-1]])

model = TensorMLP(2, [4, 1])
optimizer = Adam(model.parameters(), lr=0.01)

for epoch in range(1000):

    predictions = model(X)
    error = predictions - Y
    loss = (error * error).mean()

    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, Loss: {loss.data:.6f}")

print("\nFinal predictions:")
print(model(X).data)