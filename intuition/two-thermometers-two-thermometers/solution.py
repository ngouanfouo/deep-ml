def best_guess(readings, wobbles):
    # readings: what each thermometer says, in degrees
    # wobbles: how much each one typically misses by
    # return one best estimate of the temperature
    if len(readings) != len(wobbles) or len(readings) == 0:
        raise ValueError("readings and wobbles must be non-empty of equal length")

    for w in wobbles:
        if w < 0:
            raise ValueError("wobbles must be non-negative")
        if w == 0:
            exact = [float(r) for r, x in zip(readings, wobbles) if x == 0]
            return sum(exact) / len(exact)

    weights = [1.0 / (float(w) ** 2) for w in wobbles]
    total_weight = sum(weights)
    return sum(float(r) * wt for r, wt in zip(readings, weights)) / total_weight