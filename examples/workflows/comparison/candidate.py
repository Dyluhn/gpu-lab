"""Use the order of the centers to compare only the two nearest neighbors."""

from bisect import bisect_left

CENTERS = tuple(range(-8192, 8193, 2))


def nearest(sample):
    right = bisect_left(CENTERS, sample)
    if right == 0:
        return CENTERS[0]
    if right == len(CENTERS):
        return CENTERS[-1]
    lo, hi = CENTERS[right - 1], CENTERS[right]
    return lo if sample - lo <= hi - sample else hi


def predict(request):
    return [nearest(sample) for sample in request["input"]]
