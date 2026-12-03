import numpy as np


def similarity(search, doc):
    # search: what someone typed, doc: a document
    # both count words: [cat, dog, fish]
    # "cat cat fish" -> np.array([2., 0., 1.])
    # Return one number. Higher means more similar.
    s = np.asarray(search, dtype=float)
    d = np.asarray(doc, dtype=float)

    norm_s = np.linalg.norm(s)
    norm_d = np.linalg.norm(d)
    if norm_s == 0.0 or norm_d == 0.0:
        return 0.0

    return float(np.dot(s, d) / (norm_s * norm_d))
    