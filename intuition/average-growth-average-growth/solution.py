def average_growth(factors):
    # factors: one per year, e.g. [1.5, 0.5] is +50% then -50%
    # return one yearly factor that stands for all the years
    if not factors:
        return None
    product = 1.0
    for f in factors:
        product *= f
    return product ** (1.0 / len(factors))