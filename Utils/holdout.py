"""P4 out-of-distribution hold-out for pretraining.

train.py --holdout <group> drops every frame of the group from the pretraining set right after
loading, i.e. before the normalisation constants are computed and before the train / valid / test
split, so the encoder never sees a held-out frame. --holdout none (default) changes nothing.

Groups (the downstream counterpart is d0/holdout.py, same rules):
  story13    stories == 13             (interpolation, design space 11-14)
  xbay5      X-direction bays == 5     (extrapolation in bay count, design space 2-5)
  xspan1000  X-direction span == 1000 cm (extrapolation in span, design space 600 / 800 / 1000 cm)

Geometry from the raw (unnormalised) node features, layout in Utils/feature_layout.py and
DataGeneration/structure2graph_pretrain.py:
  stories = x[:, 2] = grid_num[2]   (storeys above the base; e2k STORY lines minus 1F)
  X bays  = x[:, 0] = grid_num[0]   (len(x_grid) - 1)
  X span  = nonzero x_n / x_p face "length" (columns 10, 21) = X-beam length from the e2k
Spans are equal inside a direction, so every frame has exactly one X span. Checked against the
e2k STORY / GRID lines on sampled frames (tests/test_holdout.py).
"""
import torch

from Utils import feature_layout as FL

GROUPS = {
    "story13": ("st", 13),
    "xbay5": ("bx", 5),
    "xspan1000": ("xspan", 1000),
}
CHOICES = ["none"] + list(GROUPS)

COL_SPAN_X, COL_SPAN_Y, COL_STORIES = 0, 1, 2
_LEN = FL.FACE_ATTRS.index("length")
X_LENGTH_COLS = tuple(FL.FACE_START + FL.FACES.index(f) * FL.FACE_WIDTH + _LEN for f in ("x_n", "x_p"))  # 10, 21
Y_LENGTH_COLS = tuple(FL.FACE_START + FL.FACES.index(f) * FL.FACE_WIDTH + _LEN for f in ("y_n", "y_p"))  # 32, 43


def _single_span(x, cols, name):
    v = x[:, list(cols)].flatten()
    vals = sorted({round(float(t), 3) for t in v[v > 0]})
    if len(vals) != 1:
        raise ValueError(f"expected one {name} span per frame, got {vals}")
    s = vals[0]
    return int(s) if s == int(s) else s


def frame_geometry(graph):
    """{st, bx, by, xspan, yspan} of one raw 73-column graph (before normalisation)."""
    x = graph.x
    if x.dim() != 2 or x.shape[1] != FL.NODE_DIM_FULL:
        raise ValueError(f"expected raw node features with {FL.NODE_DIM_FULL} columns, got {tuple(x.shape)}")
    head = x[:, :3]
    if not torch.equal(head, head[:1].expand_as(head)):
        raise ValueError("span / story counts differ across nodes")
    st, bx, by = int(x[0, COL_STORIES]), int(x[0, COL_SPAN_X]), int(x[0, COL_SPAN_Y])
    gn = getattr(graph, "grid_num", None)
    if gn is not None and [int(t) for t in gn] != [bx, by, st]:
        raise ValueError(f"grid_num {[int(t) for t in gn]} disagrees with x[:, :3] = {[bx, by, st]}")
    return {"st": st, "bx": bx, "by": by,
            "xspan": _single_span(x, X_LENGTH_COLS, "X"), "yspan": _single_span(x, Y_LENGTH_COLS, "Y")}


def is_held_out(geom, group):
    if group not in GROUPS:
        raise KeyError(f"unknown hold-out group {group!r}; expected one of {sorted(GROUPS)}")
    key, value = GROUPS[group]
    return geom[key] == value


def drop_held_out(graphs, group):
    """(kept graphs in their original order, number removed). group 'none' returns graphs unchanged."""
    if group == "none":
        return graphs, 0
    kept = [g for g in graphs if not is_held_out(frame_geometry(g), group)]
    return kept, len(graphs) - len(kept)
