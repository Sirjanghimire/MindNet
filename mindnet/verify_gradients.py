import numpy as np
import torch

from tensor import Tensor
from tensor_nn import TensorMLP

np.random.seed(42)

X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = Tensor([[-1], [1], [1], [-1]])

model = TensorMLP(2, [4, 1])

# MindNet forward and backward passes
prediction = model(X)
error = prediction - Y
loss = (error * error).mean()

loss.backward()

# Create identical parameters in PyTorch
torch_parameters = [
    torch.tensor(
        p.data.copy(),
        dtype=torch.float64,
        requires_grad=True
    )
    for p in model.parameters()
]

torch_X = torch.tensor(X.data, dtype=torch.float64)
torch_Y = torch.tensor(Y.data, dtype=torch.float64)

# PyTorch forward and backward passes
torch_prediction = torch_X

for i in range(0, len(torch_parameters), 2):

    W = torch_parameters[i]
    b = torch_parameters[i + 1]

    torch_prediction = (torch_prediction @ W + b).tanh()

torch_loss = ((torch_prediction - torch_Y)**2).mean()

torch_loss.backward()

# Verification function
def compare(name, a, b):

    difference = np.max(np.abs(a - b))

    print(f"{name}: Difference = {difference:.12e}")

    np.testing.assert_allclose(
        a, b, rtol=1e-7, atol=1e-9
    )

# Compare predictions and loss
compare(
    "Predictions",
    prediction.data,
    torch_prediction.detach().numpy()
)

compare("Loss", loss.data, torch_loss.item())

# Compare parameter gradients
for i, (p, tp) in enumerate(
    zip(model.parameters(), torch_parameters)
):

    compare(
        f"Parameter {i} gradient",
        p.grad,
        tp.grad.numpy()
    )

print("\nAll verification tests passed!")