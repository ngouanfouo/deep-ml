import numpy as np


def oddness(value, readings):
    # value: one reading to judge
    # readings: every sensor's reading, value included
    # return how unusual value is (0 = typical)
    arr = np.asarray(readings, dtype=float)
    if arr.size == 0:
        return 0.0

    typical = np.median(arr)
    typical_gap = np.median(np.abs(arr - typical))
    distance = abs(float(value) - float(typical))

    if distance == 0.0:
        return 0.0
    if typical_gap == 0.0:
        return float("inf")

    return float(distance / typical_gap)