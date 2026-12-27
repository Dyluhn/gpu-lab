"""Replace the example with a model or SDK. Everything outside predict runs once."""

WEIGHTS = [[1.0, -2.0, 0.5], [0.0, 1.0, 1.0]]


def predict(request):
    features = request["input"]
    return [sum(x * weight for x, weight in zip(features, row, strict=True)) for row in WEIGHTS]
