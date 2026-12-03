def classify(point, known_points, labels):
    # point: a new fruit, [size, redness]
    # known_points: fruits you already know, one [size, redness] each
    # labels: their names, e.g. "apple"
    # return the label of the known fruit it's most like
    if len(known_points) == 0 or len(known_points) != len(labels):
        raise ValueError("known_points and labels must be non-empty and of equal length")

    px, py = float(point[0]), float(point[1])
    best_label = None
    best_dist_sq = float("inf")

    for (kx, ky), label in zip(known_points, labels):
        dx = px - float(kx)
        dy = py - float(ky)
        dist_sq = dx * dx + dy * dy
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_label = label

    return best_label