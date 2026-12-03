import statistics

def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    if not values:
        return None
    return statistics.pstdev(values)