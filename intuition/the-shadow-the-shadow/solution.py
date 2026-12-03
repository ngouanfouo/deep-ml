import math


def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    ax, ay = arrow
    dx, dy = direction
    length = math.hypot(dx, dy)
    if length == 0.0:
        raise ValueError("direction must be non-zero")
    return (ax * dx + ay * dy) / length