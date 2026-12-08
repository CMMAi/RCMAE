"""Exact ETABS (e2k) lookups used by structure2graph_pretrain / _static / _NRHA.

Old behaviour ("transposed lookup" bug): each generator searched the e2k
points with

    if (px == x and py == y) or (py == x and px == y):
        point_name = point

over ALL points, so a point at the transposed location (y, x) also matched and the LAST match in
e2k order won. The member then got the column / beam line (and hence the hinges_properties entry:
Mn, Mn_neg, My, rotation parameters) of another member; a beam whose two matched points formed no
line silently kept the previous member's beam name. The OpenSees model (generate_OpenSees.OP_elements)
always used the exact (x, y) match, so only the graph inputs were wrong.

Now: exact coordinate match only, and anything other than exactly one hit raises. The comparison
itself is kept as in the old code (int(...) for member lookups, float(...) for the node lookup).
"""


def find_point(points, x, y, cast=int):
    """Name of the unique e2k point with cast(px) == x and cast(py) == y."""
    hits = [p for p in points if cast(points[p][0]) == x and cast(points[p][1]) == y]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one e2k point at ({x}, {y}), found {hits}")
    return hits[0]


def find_column_line(column_lines, point_name):
    """Unique column line whose point is point_name (int)."""
    hits = [c for c in column_lines if int(column_lines[c][0]) == point_name]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one column line at point {point_name}, found {hits}")
    return hits[0]


def find_beam_line(beam_lines, point1_name, point2_name):
    """Unique beam line point1_name -> point2_name (ints, in this order)."""
    hits = [
        b
        for b in beam_lines
        if int(beam_lines[b][0]) == point1_name and int(beam_lines[b][1]) == point2_name
    ]
    if len(hits) != 1:
        raise ValueError(
            f"expected exactly one beam line {point1_name}->{point2_name}, found {hits}"
        )
    return hits[0]
