"""Generate the legacy golden file from the ORIGINAL model code (before the masking fixes).

Run once, before any model code change, from the worktree root:
    python tests/golden/make_golden.py
It refuses to overwrite an existing golden file.
Everything runs on CPU with fixed seeds and synthetic graphs (tests/helpers.py).
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from helpers import make_batch, make_ae, POS  # noqa: E402
from Utils import utils  # noqa: E402

OUT = os.path.join(HERE, "legacy_golden.pt")


def legacy_case(sizes, mask_rate, noise_rate, seed):
    batch = make_batch(sizes, seed=seed)
    model = make_ae("legacy-noarg", mask_rate=mask_rate, seed=seed)
    model.eval()
    torch.manual_seed(seed + 1)
    x = batch.x.clone()
    out, latent, masked = model(x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, noise_rate)
    y = utils.retrieve_masked_y(batch.x.clone(), masked, batch.ptr, POS)
    o = utils.retrieve_masked_y(out, masked, batch.ptr, POS)
    loss = F.mse_loss(o, y)
    return dict(
        sizes=sizes, mask_rate=mask_rate, noise_rate=noise_rate, seed=seed,
        x_after_forward=x, output=out.detach(), latent=latent.detach(), masked=masked,
        loss=loss.detach(), state_keys=sorted(model.state_dict().keys()),
    )


def mask_x_case(sizes, masked, noise_rate, seed):
    """Original mask_x / remask_embeddings on an explicit masked index list."""
    batch = make_batch(sizes, seed=seed)
    model = make_ae("legacy-noarg", mask_rate=0.5, seed=seed)
    with torch.no_grad():
        model.enc_node_mask_token.fill_(-3.0)
        model.enc_edge_mask_token.fill_(-5.0)
        model.dec_node_mask_token.fill_(-7.0)
        model.dec_edge_mask_token.fill_(-9.0)
    torch.manual_seed(seed + 2)
    x, ea = model.mask_x(batch.x.clone(), batch.ptr, masked, batch.edge_attr.clone(), batch.edge_index, noise_rate)
    lat = torch.arange(batch.num_nodes * 8, dtype=torch.float32).reshape(batch.num_nodes, 8)
    lat2, ea2 = model.remask_embeddings(lat.clone(), batch.ptr, masked, ea.clone(), batch.edge_index)
    return dict(sizes=sizes, masked=masked, noise_rate=noise_rate, seed=seed,
                x_masked=x.detach(), edge_masked=ea.detach(), latent_remasked=lat2, edge_remasked=ea2.detach())


if __name__ == "__main__":
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    golden = {
        "forward_multi": legacy_case((9, 12, 7, 15), 0.5, 0.3, 0),
        "forward_multi_seed3": legacy_case((10, 6, 14), 0.7, 0.1, 3),
        "maskx_single_nonoise": mask_x_case((12,), [[0, 3, 4, 8, 11]], 0.0, 0),
        "maskx_multi_nonoise": mask_x_case((9, 12, 7), [[1, 2], [0, 5, 6], [3]], 0.0, 0),
        "torch_version": torch.__version__,
    }
    torch.save(golden, OUT)
    print("wrote", OUT)
