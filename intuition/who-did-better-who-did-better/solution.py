import statistics

def standout(score, class_scores):
    # score: one student's mark
    # class_scores: every mark in their class, theirs included
    # return how unusual it is: 0 = average, positive = above
    if not class_scores:
        return None
    mean = statistics.fmean(class_scores)
    sd = statistics.pstdev(class_scores)
    if sd == 0:
        # everyone identical -> the only possible score is the mean
        return 0.0
    return (score - mean) / sd