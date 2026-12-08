"""Do the OpenSees models (the analysis labels) use the right hinge for every member?

Runs the generator's own generate_OpenSees.OP_elements on a frame with `op` replaced by a recorder
(no OpenSees model is built, nothing is written) and checks every zeroLength hinge element:
its moment material tag must be hinges_properties[own key][0], own key = the ETABS line at the
member's exact grid location (member name C/B_<floor>_<gx>_<gy>[_<gx2>_<gy2>]_<n>). Also counts how
many of those hinges would have received ANOTHER member's tag under the graph generator's old
transposed lookup (member_keys.py old key), to show the labels were not built with that lookup.

usage: python opensees_hinge_names.py <frame_dir> [<frame_dir> ...]
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import generators  # noqa: E402,F401  (puts DataGeneration on sys.path)
import generate_OpenSees  # noqa: E402
from member_keys import member_keys, read_geometry  # noqa: E402


class Recorder:
    def __init__(self):
        self.elements = []

    def geomTransf(self, *a):
        pass

    def element(self, *a):
        self.elements.append(a)


def check(frame_dir):
    st = os.path.join(frame_dir, "Structure")
    with open(os.path.join(st, "hinges_properties.txt")) as f:
        hinges = json.load(f)
    rec = Recorder()
    real_op = generate_OpenSees.op
    generate_OpenSees.op = rec
    try:
        generate_OpenSees.OP_elements(
            os.path.join(frame_dir, "etabs_model.e2k"),
            os.path.join(st, "outer_column.txt"), os.path.join(st, "inner_column.txt"),
            os.path.join(st, "outer_column_w_ph.txt"), os.path.join(st, "inner_column_w_ph.txt"),
            os.path.join(st, "x_beam_w_ph.txt"), os.path.join(st, "y_beam_w_ph.txt"), hinges)
    finally:
        generate_OpenSees.op = real_op
    geom = read_geometry(frame_dir)
    x_grid, y_grid = geom[0], geom[1]
    # own / old keys per (kind, floor, grid location) from the graph-member walk
    by_loc = {}
    for m in member_keys(frame_dir, geom):
        if m["kind"].endswith("column"):
            loc = ("col", m["floor"], m["xy"][0], m["xy"][1])
        else:
            loc = ("beam", m["floor"]) + tuple(m["xy"])
        by_loc[loc] = m
    tags = {}
    for fname in ("inner_column_w_ph.txt", "outer_column_w_ph.txt", "x_beam_w_ph.txt", "y_beam_w_ph.txt"):
        with open(os.path.join(st, fname)) as f:
            for name, v in json.load(f).items():
                tags[int(v[0])] = name
    n = n_ok = n_old_would_differ = 0
    examples = []
    for a in rec.elements:
        if a[0] != "zeroLength":
            continue
        name = tags[int(a[1])]
        p = name.split("_")
        floor = int(p[1])
        mats = a[a.index("-mat") + 1: a.index("-mat") + 7]
        if name.startswith("C"):
            loc = ("col", floor, float(x_grid[int(p[2])]), float(y_grid[int(p[3])]))
            got = mats[4]
            assert mats[4] == mats[5]
        else:
            loc = ("beam", floor, float(x_grid[int(p[2])]), float(y_grid[int(p[3])]),
                   float(x_grid[int(p[4])]), float(y_grid[int(p[5])]))
            got = mats[5]
        m = by_loc[loc]
        n += 1
        n_ok += got == int(hinges[m["own_key"]][0])
        if int(hinges[m["old_key"]][0]) != got:
            n_old_would_differ += 1
            if len(examples) < 3:
                examples.append(f"{name}: OpenSees tag {got} = {m['own_key']} (graph old key {m['old_key']}, "
                                f"tag {hinges[m['old_key']][0]})")
    return dict(frame=frame_dir, hinge_elements=n, tag_equals_own_key=n_ok,
                old_graph_key_would_differ=n_old_would_differ, examples=examples)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(check(d), indent=1))
