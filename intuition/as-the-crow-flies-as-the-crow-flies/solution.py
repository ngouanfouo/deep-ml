import math

def distance(a, b):
    # a, b: points given as lists of coordinates, e.g. [3, 4]
    # return: straight-line (Euclidean) distance between them
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))