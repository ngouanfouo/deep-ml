import math


def wobble_of_average(spread, n):
    # spread: how much one person's answer wobbles, in points (a standard deviation)
    # n: how many people the poll averages
    # return how much the poll's result wobbles
    if n <= 0:
        raise ValueError("n must be positive")
    return spread / math.sqrt(n)