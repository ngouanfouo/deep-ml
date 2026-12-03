def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    if not salaries:
        return None
    s = sorted(salaries)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2