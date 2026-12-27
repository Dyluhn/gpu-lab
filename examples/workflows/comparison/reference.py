"""Find the nearest class center by exhaustive search. Ties go to the smaller center."""

CENTERS = tuple(range(-8192, 8193, 2))


def predict(request):
    return [min(CENTERS, key=lambda c: abs(c - sample)) for sample in request["input"]]
