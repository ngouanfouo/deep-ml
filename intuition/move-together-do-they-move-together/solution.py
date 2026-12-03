import math


def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    if len(xs) != len(ys) or len(xs) == 0:
        raise ValueError("xs and ys must be non-empty lists of the same length")

    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    cov_num = 0.0
    var_x_num = 0.0
    var_y_num = 0.0

    for x, y in zip(xs, ys):
        dx = float(x) - mean_x
        dy = float(y) - mean_y
        cov_num += dx * dy
        var_x_num += dx * dx
        var_y_num += dy * dy

    denom = math.sqrt(var_x_num * var_y_num)
    if denom == 0.0:
        return 0.0

    return cov_num / denom