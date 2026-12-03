def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it
    if len(taste) != len(movie):
        raise ValueError("taste and movie must have the same number of genres")
    return sum(float(t) * float(m) for t, m in zip(taste, movie))