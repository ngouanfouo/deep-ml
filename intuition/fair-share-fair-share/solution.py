def typical(values):
    # values: a list of numbers
    # return one number that stands for the whole list
    if not values:
        return None
    return sum(values) / len(values)
    