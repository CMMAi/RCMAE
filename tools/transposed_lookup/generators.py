"""The graph generators, fixed (working tree) and old (before the fix), as build_graph(args) -> Data.

fixed : DataGeneration/structure2graph_{pretrain,static}.build_graph (exact e2k lookups).
old   : the same files at OLD_COMMIT (transposed lookup), loaded from old_621b6a0/; the only textual change is
        that the final torch.save(...) line becomes `return data`, so nothing is ever written.

Pool definitions (which original graph, which raw frame, which generator arguments) are in POOLS.
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(_HERE))
DATAGEN = os.path.join(REPO, "DataGeneration")
if DATAGEN not in sys.path:
    sys.path.insert(0, DATAGEN)

OLD_COMMIT = "621b6a0"  # converter version before the transposed-lookup fix (copy in old_621b6a0/)

E_DATA = r"/path/to/raw_frames"
E_GRAPH = r"/path/to/graphs"
OUT_ROOT = os.environ.get("TL_OUT_ROOT", r"/path/to/corrected_graphs")

# generator arguments used for all pools (structure2graph_* __main__): load 0.1, col_ph_per 1/2
BASE_LOAD, LOAD, COL_PH_PER = 0.1, 0.1, 1 / 2

PRETRAIN_FILE = "structure_graph_NodeAsNode.pt"
STATIC_FILE = "structure_graph_NodeAsNode_static.pt"

# pool -> kind, original graph folder, second copy folder (must be byte-identical) or None,
#         raw frame folder
POOLS = {
    "full": ("pretrain", os.path.join(E_GRAPH, "full"), os.path.join(E_DATA, "full"), os.path.join(E_DATA, "full")),
    "full_2": ("pretrain", os.path.join(E_GRAPH, "full_2"), os.path.join(E_DATA, "full_2"), os.path.join(E_DATA, "full_2")),
    "full_modal_no_PH": ("pretrain", os.path.join(E_DATA, "full_modal_no_PH"), os.path.join(E_GRAPH, "full_modal_no_PH"),
                         os.path.join(E_DATA, "full_modal_no_PH")),
    # the 100 test frames were moved out of data/full_modal_no_PH into the graph folder; their graphs
    # keep path = <raw frames>/full_modal_no_PH/modelN (no longer exists), see PATH_MOVED
    "full_natural_period_test_no_PH": ("pretrain", os.path.join(E_GRAPH, "full_natural_period_test_no_PH"), None,
                                       os.path.join(E_GRAPH, "full_natural_period_test_no_PH")),
    "full_ph_2_static": ("static", os.path.join(E_DATA, "full_ph_2_static"), os.path.join(E_GRAPH, "full_ph_2_static"),
                         os.path.join(E_DATA, "full_ph_2_static")),
    "full_1_static": ("static", os.path.join(E_GRAPH, "full_1_static"), os.path.join(E_DATA, "full_static_1"),
                      os.path.join(E_DATA, "full_static_1")),
}
PATH_MOVED = {"full_natural_period_test_no_PH"}

# capacity columns (Mn, Mn_neg, mom_B, mom_D, mom_E, rot_C, rot_D)
EDGE_CAP = {"pretrain": list(range(4, 11)), "static": list(range(6, 13))}
# node face block (fc, b, d, length, Mn .. rot_D) = edge_attr[:, FACE_FROM_EDGE]
FACE_FROM_EDGE = {"pretrain": [1, 2, 3, 0] + list(range(4, 11)), "static": [3, 4, 5, 0] + list(range(6, 13))}
NODE_CAP = [7 + 11 * k + j for k in range(6) for j in range(4, 11)]
FACES = ["x_n", "x_p", "y_n", "y_p", "z_n", "z_p"]


def graph_file(kind):
    return PRETRAIN_FILE if kind == "pretrain" else STATIC_FILE


def list_models(pool):
    folder = POOLS[pool][1]
    names = [n for n in os.listdir(folder) if re.fullmatch(r"model\d+", n)]
    return sorted(names, key=lambda n: int(n[5:]))


OLD_DIR = os.path.join(_HERE, f"old_{OLD_COMMIT}")  # copies of DataGeneration/<name>.py at OLD_COMMIT


def _load_old_module(name):
    path = os.path.join(OLD_DIR, f"{name}.py")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            src = f.read()
    else:
        src = subprocess.run(["git", "-C", REPO, "show", f"{OLD_COMMIT}:DataGeneration/{name}.py"],
                             check=True, capture_output=True).stdout.decode("utf-8")
    src = src.replace("\r\n", "\n")
    pat = re.compile(r'^    torch\.save\(data, join\(model_path, "[^"]+"\)\)$', re.M)
    src, n = pat.subn("    return data", src)
    if n != 1:
        raise RuntimeError(f"old {name}: expected one torch.save line, found {n}")
    if "torch.save" in src.split("def gen(args)")[0]:
        raise RuntimeError("old generator still saves")
    mod = types.ModuleType(f"old_{name}")
    mod.__file__ = f"<{OLD_COMMIT}:{name}.py>"
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


_cache = {}


def module(kind, which):
    key = (kind, which)
    if key not in _cache:
        name = "structure2graph_pretrain" if kind == "pretrain" else "structure2graph_static"
        if which == "fixed":
            import importlib
            m = importlib.import_module(name)
            f = m.build_graph
        else:
            f = _load_old_module(name).generate  # old generate() with the save turned into return
        _cache[key] = f
    return _cache[key]


def gen_args(kind, frame_dir, orig_path, moved):
    """Generator arguments. model_path is built from the original graph.path string, so the re-run
    reproduces graph.path exactly; for a moved frame (PATH_MOVED) the real frame folder is used and
    the caller puts the original path string back (checked: same modelN, old folder gone)."""
    if moved:
        if os.path.exists(orig_path) or os.path.basename(orig_path) != os.path.basename(frame_dir):
            raise RuntimeError(f"moved frame: unexpected original path {orig_path!r} for {frame_dir}")
        model_path = frame_dir
    else:
        if os.path.normcase(os.path.normpath(orig_path)) != os.path.normcase(os.path.normpath(frame_dir)):
            raise RuntimeError(f"graph.path {orig_path!r} is not the frame folder {frame_dir}")
        model_path = orig_path
    if kind == "pretrain":
        return (model_path, None, BASE_LOAD, LOAD, COL_PH_PER)
    parent, m = model_path.rsplit("\\", 1)
    return (parent, m, None, BASE_LOAD, LOAD, COL_PH_PER)


def run(kind, which, args):
    f = module(kind, which)
    with contextlib.redirect_stdout(io.StringIO()):
        return f(args)
