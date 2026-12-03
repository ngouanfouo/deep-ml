def final_grade(scores, weights):
    # scores: one per piece of work, e.g. [80, 90, 70]
    # weights: how much each one counts, e.g. [20, 30, 50]
    # return one final grade
    if len(scores) != len(weights) or not scores:
        raise ValueError("scores and weights must be non-empty and equal length")
    total_w = sum(weights)
    if total_w == 0:
        raise ValueError("weights must not sum to zero")
    return sum(s * w for s, w in zip(scores, weights)) / total_w