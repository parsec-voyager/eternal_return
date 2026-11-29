"""Polygons held against each other as sets, for the checks that compare two ways of building the same thing
(level_bars.py, giant_pieces.py): the two give them in different orders, and cut on a corner either way."""

import numpy as np

# A corner adds nothing to its polygon when it's this near the line between its neighbors (outline(): the cross
# product of the two sides there, as a share of the polygon's size squared)
STRAIGHT = 1e-9


def outline(corners):
    """A polygon's corners without those that add nothing to it (one given twice, one on the line between its
    neighbors), from the first of them in the corners' own order (x, then y, then z): where a cut falls on a
    corner, which piece gets a corner there is the last bit's, and the Python and the core cut it either way"""
    corners = [c for c in corners]
    size = max(float(np.abs(np.asarray(corners)).max()), 1e-300) if corners else 1.0
    changed = True
    while changed and len(corners) > 3:
        changed = False
        for k in range(len(corners)):
            before, here, after = corners[k - 1], corners[k], corners[(k + 1) % len(corners)]
            if np.linalg.norm(np.cross(here - before, after - here)) <= STRAIGHT * size * size:
                del corners[k]
                changed = True
                break
    first = min(range(len(corners)), key=lambda k: tuple(np.round(corners[k] / size, 9))) if corners else 0
    return np.array(corners[first:] + corners[:first]).reshape(-1, 3)


def polygons(corners, sizes, codes):
    """A build's polygons in an order of their own: (corner count, code, corners), by count, code and middle, each
    as its outline()"""
    corners = np.asarray(corners, dtype=float)
    codes = np.asarray(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    found = [outline(corners[a:a + n]) for a, n in zip(starts, sizes)]
    if not found:
        return []
    middles = np.array([own.mean(axis=0) if len(own) else np.zeros(3) for own in found]).reshape(-1, 3)
    counts = np.array([len(own) for own in found])
    order = np.lexsort((np.round(middles[:, 2], 6), np.round(middles[:, 1], 6), np.round(middles[:, 0], 6), codes,
                        counts))
    return [(int(counts[i]), int(codes[i]), found[i]) for i in order]
