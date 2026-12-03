def update(average, count, new_value):
    # average: running mean over the first `count` values (0 if count == 0)
    # count:   how many values the average was computed over
    # new_value: the next value to fold in
    # return: the new average
    new_count = count + 1
    return (average * count + new_value) / new_count