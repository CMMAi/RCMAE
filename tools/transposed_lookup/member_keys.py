"""Per-member hinge keys of a structure2graph_* graph, old (buggy) vs own (exact) lookup.

Members are walked in the generators' order (inner columns, outer columns, x beams, y beams; each
member gives two consecutive directed edges 2m, 2m+1). For every member:

  own : the e2k point at exactly (x, y) (must be unique), the unique column line at that point /
        the unique beam line point1 -> point2, key "<floor>F<line>".
  old : what structure2graph_* did before the fix: a point matches if (x, y) == (px, py) OR
        (x, y) == (py, px), the LAST match in e2k order wins; column / beam line: last match; a
        beam whose two matched points form no line keeps the previous member's beam name and
        length (variables are not reset between members).

Only reads the frame's files.
"""
import contextlib
import io
import json
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATAGEN = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "DataGeneration")
if _DATAGEN not in sys.path:
    sys.path.insert(0, _DATAGEN)

import generate_OpenSees  # noqa: E402


def read_geometry(frame_dir):
    with contextlib.redirect_stdout(io.StringIO()):
        return generate_OpenSees.read_e2k(os.path.join(frame_dir, "etabs_model.e2k"))


def _load(frame_dir, name):
    with open(os.path.join(frame_dir, "Structure", name), newline="") as f:
        return json.load(f)


def member_keys(frame_dir, geometry=None):
    x_grid, y_grid, points, beam_lines, column_lines = geometry or read_geometry(frame_dir)
    out = []
    # old-generator state that survives between members
    st = dict(point_name=None, point1_name=None, point2_name=None, col_name=None,
              beam_name=None, member_length=None)

    def old_point(x, y, current):
        for point in points.keys():
            if (int(points[point][0]) == x and int(points[point][1]) == y) or (
                int(points[point][1]) == x and int(points[point][0]) == y
            ):
                current = int(point)
        return current

    def own_point(x, y):
        hits = [int(p) for p in points if int(points[p][0]) == x and int(points[p][1]) == y]
        if len(hits) != 1:
            raise RuntimeError(f"{len(hits)} e2k points at ({x}, {y}) in {frame_dir}")
        return hits[0]

    for kind, fname in (("inner_column", "inner_column.txt"), ("outer_column", "outer_column.txt")):
        d = _load(frame_dir, fname)
        for name in d:
            floor = int(name.split("_")[1])
            x, y = float(d[name][0]), float(d[name][1])
            st["point_name"] = old_point(x, y, st["point_name"])
            for col in column_lines:
                if int(column_lines[col][0]) == st["point_name"]:
                    st["col_name"] = col
            p = own_point(x, y)
            cols = [c for c in column_lines if int(column_lines[c][0]) == p]
            if len(cols) != 1:
                raise RuntimeError(f"{len(cols)} column lines at point {p}")
            out.append(dict(kind=kind, name=name, floor=floor, xy=(x, y),
                            gx=int(name.split("_")[2]), gy=int(name.split("_")[3]),
                            own_points=(p,), old_points=(st["point_name"],),
                            own_key=f"{floor}F{cols[0]}", old_key=f"{floor}F{st['col_name']}",
                            stale=False, own_length=None, old_length=None))
    for kind, fname in (("x_beam", "x_beam.txt"), ("y_beam", "y_beam.txt")):
        d = _load(frame_dir, fname)
        for name in d:
            floor = int(name.split("_")[1])
            x1, y1 = float(d[name][0]), float(d[name][1])
            x2, y2 = float(d[name][3]), float(d[name][4])
            st["point1_name"] = old_point(x1, y1, st["point1_name"])
            st["point2_name"] = old_point(x2, y2, st["point2_name"])
            found = False
            for beam in beam_lines:
                if int(beam_lines[beam][0]) == st["point1_name"] and int(beam_lines[beam][1]) == st["point2_name"]:
                    st["beam_name"] = beam
                    st["member_length"] = float(beam_lines[beam][2])
                    found = True
            p1, p2 = own_point(x1, y1), own_point(x2, y2)
            beams = [b for b in beam_lines if int(beam_lines[b][0]) == p1 and int(beam_lines[b][1]) == p2]
            if len(beams) != 1:
                raise RuntimeError(f"{len(beams)} beam lines {p1}->{p2}")
            out.append(dict(kind=kind, name=name, floor=floor, xy=(x1, y1, x2, y2),
                            gx=None, gy=None,
                            own_points=(p1, p2), old_points=(st["point1_name"], st["point2_name"]),
                            own_key=f"{floor}F{beams[0]}", old_key=f"{floor}F{st['beam_name']}",
                            stale=not found, own_length=float(beam_lines[beams[0]][2]),
                            old_length=st["member_length"]))
    return out
