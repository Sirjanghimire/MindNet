import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from tensor import Tensor
from tensor_nn import TensorMLP
from optim import SGD, Adam


app = FastAPI(title="MindNet API")


class TrainingRequest(BaseModel):

    epochs: int = Field(default=1000, ge=1, le=5000)

    learning_rate: float = Field(
        default=0.1, gt=0, le=1
    )

    hidden_neurons: int = Field(
        default=4, ge=1, le=32
    )

    optimizer: Literal["sgd", "adam"] = "adam"


@app.get("/")
def home():

    return {"message": "MindNet API is running"}


@app.post("/train")
def train(request: TrainingRequest):

    np.random.seed(42)

    X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = Tensor([[-1], [1], [1], [-1]])

    model = TensorMLP(
        2, [request.hidden_neurons, 1]
    )

    optimizer_class = (
        Adam if request.optimizer == "adam" else SGD
    )

    optimizer = optimizer_class(
        model.parameters(),
        lr=request.learning_rate
    )

    loss_history = []

    for epoch in range(request.epochs):

        predictions = model(X)

        error = predictions - Y
        loss = (error * error).mean()

        loss_history.append(float(loss.data))

        loss.backward()
        optimizer.step()

    predictions = model(X)

    error = predictions - Y
    final_loss = (error * error).mean()

    accuracy = np.mean(
        np.where(predictions.data >= 0, 1, -1) == Y.data
    )

    return {
        "loss_history": loss_history,
        "final_loss": float(final_loss.data),
        "predictions": predictions.data.tolist(),
        "accuracy": float(accuracy),
        "total_parameters": sum(
            p.data.size for p in model.parameters()
        )
    }
from pathlib import Path
from fastapi.staticfiles import StaticFiles

frontend_path = Path(__file__).resolve().parent.parent / "frontend"

app.mount(
    "/playground",
    StaticFiles(directory=frontend_path, html=True),
    name="playground"
)