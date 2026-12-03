import numpy as np


def scores(movies, taste):
    # movies: the catalogue (a numpy array), one row per movie: how much of each genre it has
    # taste: how much you like each genre (a numpy array), the same genres in the same order
    # return how much you'll enjoy each movie: one score per movie
    movies_arr = np.asarray(movies, dtype=float)
    taste_arr = np.asarray(taste, dtype=float)

    if movies_arr.ndim != 2:
        raise ValueError("movies must be a 2D array with one row per movie")
    if taste_arr.ndim != 1 or movies_arr.shape[1] != taste_arr.shape[0]:
        raise ValueError("taste must be a 1D array matching the number of genre columns")

    return movies_arr @ taste_arr