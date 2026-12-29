from engine import Value


def mse_loss(predictions, targets):

    if len(predictions) != len(targets) or not predictions:
        raise ValueError("Predictions and targets must have equal, nonzero length")

    loss = Value(0.0)

    for prediction, target in zip(predictions, targets):

        if not isinstance(target, Value):
            target = Value(target)

        loss = loss + (prediction - target) ** 2

    return loss * Value(1 / len(targets))