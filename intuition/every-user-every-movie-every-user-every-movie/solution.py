import numpy as np


def all_scores(movies, tastes):
    # movies: the catalogue (a numpy array), one row per movie: how much of each genre it has
    # tastes: everyone's tastes (a numpy array), one column per person: tastes[:, j] is how much person j likes each genre
    # return a table: one row per movie, one column per person, each cell how much that person will enjoy that movie
    movies_arr = np.asarray(movies, dtype=float)
    tastes_arr = np.asarray(tastes, dtype=float)

    if movies_arr.ndim != 2 or tastes_arr.ndim != 2:
        raise ValueError("movies and tastes must both be 2D arrays")
    if movies_arr.shape[1] != tastes_arr.shape[0]:
        raise ValueError("number of movie genre columns must match number of taste genre rows")

    return movies_arr @ tastes_arr