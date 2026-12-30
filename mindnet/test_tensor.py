from tensor import Tensor

x = Tensor([[1, 2],
            [3, 4]])

W = Tensor([[2],
            [1]])

b = Tensor([1])

y = Tensor([[4],
            [10]])

# Forward propagation
prediction = x @ W + b

error = prediction - y

loss = (error * error).mean()

# Backward propagation
loss.backward()

print("Prediction:")
print(prediction.data)

print("Loss:", loss.data)

print("Weight gradients:")
print(W.grad)

print("Bias gradient:", b.grad)