"""normalize_graphs_in_place must give exactly the graphs and norm_dict of normalize_dataset_wo_mask
(it only releases the raw frames as it goes). Runs on real pretraining graphs when they are present."""
import copy
import os

import pytest
import torch

from Utils import normalization

ROOT = os.environ.get("RCMAE_TEST_GRAPHS", r"/path/to/corrected_graphs/full")
FILE = "structure_graph_NodeAsNode.pt"


def load(n):
    names = sorted((d for d in os.listdir(ROOT) if d.startswith("model")), key=lambda d: int(d[5:]))[:n]
    return [torch.load(os.path.join(ROOT, d, FILE), weights_only=False) for d in names]


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="no local pretraining graphs")
def test_in_place_equals_copying_version():
    raw = load(40)
    ref, ref_nd = normalization.normalize_dataset_wo_mask(copy.deepcopy(raw))
    graphs = copy.deepcopy(raw)
    out, nd = normalization.normalize_graphs_in_place(graphs)
    assert out is graphs and len(out) == len(ref)
    assert nd == ref_nd
    for a, b in zip(out, ref):
        assert sorted(a.keys()) == sorted(b.keys())
        for k in a.keys():
            va, vb = a[k], b[k]
            if torch.is_tensor(va):
                assert va.dtype == vb.dtype and torch.equal(va, vb), k
            else:
                assert va == vb, k
