from dataclasses import dataclass

import torch
import torch.nn as nn
import torch_geometric as tg
from torch_geometric.nn import global_mean_pool
from .layers import *

MASKING_MODES = ("legacy", "fixed")


@dataclass
class MaskPlan:
    """All random decisions of one masked forward pass (fixed masking only).

    masked:         bool[N]  nodes selected for masking (token nodes and noise nodes)
    noise:          bool[N]  masked nodes that copy another node's attributes (subset of masked)
    noise_src:      long[N]  source node of each noise node (global index, same graph, may be itself)
    edge_noise_src: long[E]  source edge of each edge touching a noise node (global index, same graph)
    """

    masked: torch.Tensor
    noise: torch.Tensor
    noise_src: torch.Tensor
    edge_noise_src: torch.Tensor


class GraphLatentEncoder(nn.Module):
    def __init__(
        self,
        node_dim,
        edge_dim,
        gnn_num_layers,
        head_num,
        gnn_hidden_dim,
        latent_dim,
        _norm=True,
        act=True,
    ):
        super(GraphLatentEncoder, self).__init__()
        self.gnn_num_layers = gnn_num_layers
        self.conv_layers = nn.ModuleList()
        self.act = act
        self._norm = _norm
        if _norm:
            self.norm = nn.LayerNorm(gnn_hidden_dim)
            self.last_norm = nn.LayerNorm(latent_dim)
        self.activation = nn.ReLU()  # Adding activation function here

        for i in range(gnn_num_layers):
            in_dim = node_dim if i == 0 else gnn_hidden_dim
            out_dim = latent_dim if i == (gnn_num_layers - 1) else gnn_hidden_dim
            self.conv_layers.append(
                tg.nn.GATv2Conv(
                    in_dim, out_dim, heads=head_num, concat=False, edge_dim=edge_dim
                )
            )

    def forward(self, x, edge_index, edge_attr, batch):
        # Set edge_attr to None as per current configuration
        for i in range(self.gnn_num_layers):
            if i == 0:
                x, (return_edge_index, attention_weights) = self.conv_layers[i](
                    x, edge_index, edge_attr, return_attention_weights=True
                )
            else:
                x = self.conv_layers[i](x, edge_index, edge_attr)

            # Apply activation after each GAT layer except the final one
            if i < self.gnn_num_layers - 1:
                if self.act:
                    x = self.activation(x)
                if self._norm:
                    x = self.norm(x)

        # Apply layer norm after final GAT layer
        if self._norm:
            x = self.last_norm(x)

        latent = x

        return latent, return_edge_index, attention_weights


class GraphLatentDecoder(nn.Module):
    def __init__(
        self,
        latent_dim,
        node_dim,
        position_dim,
        decoder_type,
        decoder_hidden_dim,
        decoder_layers,
        decoder_head_num,
        decoder_edge_dim,
        act=True,
        position_feature=False,
    ):
        super(GraphLatentDecoder, self).__init__()

        self.node_dim = node_dim
        self.latent_dim = latent_dim
        self.position_dim = position_dim

        if position_feature:
            self.input_dim = latent_dim + self.position_dim
            self.output_dim = node_dim - self.position_dim
        else:
            self.input_dim = latent_dim
            self.output_dim = node_dim

        self.act = act

        self.decoder_type = decoder_type
        self.activation = nn.ReLU()  # Adding activation function here
        self.position_feature = position_feature

        if decoder_type == "MLP":
            self.decoder = MLP(
                self.input_dim,
                [decoder_hidden_dim for i in range(decoder_layers)],
                self.output_dim,
                act=self.act,
                dropout=True,
            )
        elif decoder_type == "GAT":
            self.conv_layers = nn.ModuleList()
            for i in range(decoder_layers):
                in_dim = self.input_dim if i == 0 else decoder_hidden_dim
                out_dim = (
                    self.output_dim if i == (decoder_layers - 1) else decoder_hidden_dim
                )
                self.conv_layers.append(
                    tg.nn.GATv2Conv(
                        in_dim,
                        out_dim,
                        heads=decoder_head_num,
                        concat=False,
                        edge_dim=decoder_edge_dim,
                    )
                )
        else:
            raise ValueError("Decoder type not supported")

    # True reproduces the original behaviour (bug B): every node of graph b
    # receives latent[b], the latent of global node b, instead of its own.
    # GraphAutoEncoder(masking="fixed") sets this to False.
    legacy_latent_indexing = True

    def create_x_graph(self, node, ptr, latent):
        bs = len(ptr) - 1
        x = torch.zeros(node.shape[0], self.input_dim).to(node.device)

        x[:, : self.position_dim] = node[:, : self.position_dim]

        if not self.legacy_latent_indexing:
            # fixed: each node receives its own latent vector
            x[:, self.position_dim :] = latent
            return x

        for b in range(bs):
            x[ptr[b] : ptr[b + 1], self.position_dim :] = latent[b]
        return x

    def forward(self, latent, node, ptr, device, edge_index, edge_attr):
        latent = latent.to(device)
        node = node.to(device)

        if self.position_feature:
            decoder_input = self.create_x_graph(node, ptr, latent)
        else:
            decoder_input = latent

        if self.decoder_type == "MLP":
            node_out = self.decoder(decoder_input)
        elif self.decoder_type == "GAT":
            for i in range(len(self.conv_layers)):
                if i == 0:
                    node_out, (return_edge_index, attention_weights) = self.conv_layers[
                        i
                    ](
                        decoder_input,
                        edge_index,
                        edge_attr,
                        return_attention_weights=True,
                    )
                else:
                    node_out = self.conv_layers[i](node_out, edge_index, edge_attr)

                # Apply activation function after each GAT layer except the final one
                if self.act and i < len(self.conv_layers) - 1:
                    node_out = self.activation(node_out)

        return node_out


class GraphAutoEncoder(nn.Module):
    def __init__(
        self,
        node_dim,
        edge_dim,
        gnn_num_layers,
        head_num,
        gnn_hidden_dim,
        latent_dim,
        position_dim,
        device,
        decoder_hidden_dim,
        decoder_layers,
        decoder_head_num,
        norm,
        act,
        decoder_type="MLP",
        position_feature=False,
        mask_rate=0.15,
        masking="legacy",
    ):
        super(GraphAutoEncoder, self).__init__()
        if masking not in MASKING_MODES:
            raise ValueError(f"masking must be one of {MASKING_MODES}, got {masking!r}")
        if masking == "legacy" and mask_rate == 0:
            raise ValueError(
                "masking='legacy' with mask_rate=0 gives an empty loss (NaN); "
                "use masking='fixed', which reconstructs all nodes when mask_rate=0"
            )
        self.masking = masking
        self.graphLatentEncoder = GraphLatentEncoder(
            node_dim,
            edge_dim,
            gnn_num_layers,
            head_num,
            gnn_hidden_dim,
            latent_dim,
            norm,
            act,
        )
        self.graphLatentDecoder = GraphLatentDecoder(
            latent_dim,
            node_dim,
            position_dim,
            decoder_type,
            decoder_hidden_dim,
            decoder_layers,
            decoder_head_num,
            edge_dim,
            act,
            position_feature,
        )
        self.device = device
        self.position_feature = position_feature
        self.position_dim = position_dim

        # Mask tokens
        if position_feature:
            self.enc_node_mask_token = nn.Parameter(
                torch.zeros(1, node_dim - self.position_dim)
            )
            self.enc_edge_mask_token = nn.Parameter(torch.zeros(1, edge_dim))
            self.dec_node_mask_token = nn.Parameter(torch.zeros(1, latent_dim))
            self.dec_edge_mask_token = nn.Parameter(torch.zeros(1, edge_dim))
        else:
            self.enc_node_mask_token = nn.Parameter(torch.zeros(1, node_dim))
            self.enc_edge_mask_token = nn.Parameter(torch.zeros(1, edge_dim))
            self.dec_node_mask_token = nn.Parameter(torch.zeros(1, latent_dim))
            self.dec_edge_mask_token = nn.Parameter(torch.zeros(1, edge_dim))

        # Fraction of nodes to mask per forward pass
        self.mask_rate = mask_rate
        self.graphLatentDecoder.legacy_latent_indexing = masking == "legacy"

    def generate_masked_indexes(self, ptr):
        """
        Randomly sample which nodes to mask in each sub-graph of the batch
        according to self.mask_rate.

        ptr: torch.Tensor (prefix sums of node indices per sub-graph).
        Returns a list of lists: masked_indexes[b] is a list of node indices
        (relative to the entire batch) to mask in the b-th sub-graph.
        """
        masked_indexes = []
        # For each sub-graph in the batch
        for b in range(len(ptr) - 1):
            start_idx = ptr[b].item()
            end_idx = ptr[b + 1].item()
            num_nodes = end_idx - start_idx

            # Number of nodes to mask in this sub-graph
            mask_count = int(num_nodes * self.mask_rate)
            if mask_count == 0:
                # If mask_count is 0, no nodes are masked in this sub-graph
                masked_indexes.append([])
                continue

            # Get random permutation of [0, 1, ..., num_nodes-1]
            perm = torch.randperm(num_nodes)
            # Take the first 'mask_count' as masked (local indices)
            masked_local_indices = perm[:mask_count]
            # Convert local to global
            masked_global_indices = (masked_local_indices).tolist()
            masked_indexes.append(masked_global_indices)

        return masked_indexes

    def mask_x(self, x, ptr, masked_indexes, edge_attr, edge_index, noise_rate=0.1):
        """
        For each masked node, either replace with 'enc_node_mask_token' or
        use noisy features from another random node (with probability noise_rate).
        Also mask corresponding edges by setting edge_attr to 'enc_edge_mask_token'.
        """
        for b in range(len(ptr) - 1):

            for index in masked_indexes[b]:
                if torch.rand(1) < noise_rate:
                    chosen_noise_index = torch.randperm(ptr[b + 1] - ptr[b])[0]
                    if self.position_feature:
                        x[ptr[b] + index, self.position_dim :] = x[
                            ptr[b] + chosen_noise_index, self.position_dim :
                        ]
                    else:
                        x[ptr[b] + index, :] = x[ptr[b] + chosen_noise_index]
                    edge_mask = (
                        (edge_index[0] >= ptr[b])
                        & (edge_index[0] < ptr[b + 1])
                        & (
                            (edge_index[0] == ptr[b] + index)
                            | (edge_index[1] == ptr[b] + index)
                        )
                    )
                    edge_mask_index = torch.where(edge_mask)[0]

                    for num in edge_mask_index:
                        # get the chosen noise edge index from chosen noise index
                        chosen_noise_edge_index = torch.randperm(edge_attr.shape[0])[0]
                        edge_attr[num] = edge_attr[chosen_noise_edge_index]

                else:
                    if self.position_feature:
                        x[ptr[b] + index, self.position_dim :] = (
                            self.enc_node_mask_token
                        )
                    else:
                        x[ptr[b] + index, :] = self.enc_node_mask_token
                    edge_mask = (
                        (edge_index[0] >= ptr[b])
                        & (edge_index[0] < ptr[b + 1])
                        & ((edge_index[0] == index) | (edge_index[1] == index))
                    )
                    edge_mask_index = torch.where(edge_mask)[0]
                    for num in edge_mask_index:
                        edge_attr[num] = self.enc_edge_mask_token
        return x, edge_attr

    def remask_embeddings(self, latent, ptr, masked_indexes, edge_attr, edge_index):
        """
        After obtaining latent node embeddings, re-mask the same node positions
        with 'dec_node_mask_token', and corresponding edges with 'dec_edge_mask_token'.
        """
        for b in range(len(ptr) - 1):

            for index in masked_indexes[b]:

                latent[ptr[b] + index, :] = self.dec_node_mask_token
                edge_mask = (
                    (edge_index[0] >= ptr[b])
                    & (edge_index[0] < ptr[b + 1])
                    & ((edge_index[0] == index) | (edge_index[1] == index))
                )
                edge_mask_index = torch.where(edge_mask)[0]
                for num in edge_mask_index:
                    edge_attr[num] = self.dec_edge_mask_token

        return latent, edge_attr

    def concat_position_feature_back(self, output, node, ptr):
        """
        If using position features, place the original position features
        back into the final reconstruction so that we only reconstruct
        the non-position features.
        """
        bs = len(ptr) - 1
        output_with_position = torch.zeros_like(node).to(self.device)
        for b in range(bs):
            start_idx = ptr[b].item()
            end_idx = ptr[b + 1].item()
            # Copy original position features
            output_with_position[start_idx:end_idx, : self.position_dim] = node[
                start_idx:end_idx, : self.position_dim
            ]
            # Put the decoded part
            output_with_position[start_idx:end_idx, self.position_dim :] = output[
                start_idx:end_idx, :
            ]
        return output_with_position

    def forward(self, x, edge_index, edge_attr, batch, ptr, noise_rate=0.1, plan=None):
        """
        Masked forward pass.

        masking="legacy": the original loop implementation, unchanged (includes bugs B, C, C2).
            Returns (output, latent, masked_indexes) with masked_indexes a per-graph list of
            local node indices. Passing `plan` raises ValueError.
        masking="fixed": vectorized implementation with bugs B, C, C2 fixed.
            Returns (output, latent, recon_mask) with recon_mask a bool[N] of the nodes the loss
            should reconstruct. `plan` (a MaskPlan) may be injected; it is validated.
        """
        if self.masking == "legacy":
            if plan is not None:
                raise ValueError("a MaskPlan can only be injected with masking='fixed'")
            return self._forward_legacy(x, edge_index, edge_attr, batch, ptr, noise_rate)
        return self._forward_fixed(x, edge_index, edge_attr, batch, ptr, noise_rate, plan)

    # ------------------------------------------------------------------ fixed masking

    def _attr_start(self):
        """First attribute column: position columns are never masked or copied."""
        return self.position_dim if self.position_feature else 0

    def sample_mask_plan(self, batch, ptr, edge_index, noise_rate):
        """Draw a MaskPlan: floor(n_b * mask_rate) masked nodes per graph; each masked node is a
        noise node independently with probability noise_rate; noise sources are drawn uniformly
        from the same graph (a node may be its own source), noise edge sources from the same
        graph's edges."""
        device = batch.device
        n = batch.numel()
        counts = ptr[1:] - ptr[:-1]
        # double precision so the quota equals Python's int(n_b * mask_rate) used by legacy
        k = torch.floor(counts.double() * float(self.mask_rate)).long()

        order = torch.argsort(batch.double() * 2.0 + torch.rand(n, device=device, dtype=torch.float64))
        rank = torch.arange(n, device=device) - ptr[batch[order]]
        masked = torch.zeros(n, dtype=torch.bool, device=device)
        masked[order] = rank < k[batch[order]]

        noise = masked & (torch.rand(n, device=device) < noise_rate)
        offs = torch.floor(torch.rand(n, device=device, dtype=torch.float64) * counts[batch].double()).long()
        noise_src = ptr[batch] + torch.minimum(offs, counts[batch] - 1)

        e_graph = batch[edge_index[0]]
        n_graphs = counts.numel()
        e_order = torch.argsort(e_graph, stable=True)
        e_count = torch.bincount(e_graph, minlength=n_graphs)
        e_ptr = torch.cat([e_count.new_zeros(1), e_count.cumsum(0)])
        e_offs = torch.floor(
            torch.rand(e_graph.numel(), device=device, dtype=torch.float64) * e_count[e_graph].double()
        ).long()
        e_offs = torch.minimum(e_offs, (e_count[e_graph] - 1).clamp_min(0))
        edge_noise_src = e_order[e_ptr[e_graph] + e_offs]
        return MaskPlan(masked=masked, noise=noise, noise_src=noise_src, edge_noise_src=edge_noise_src)

    @staticmethod
    def validate_mask_plan(plan, x, edge_index, batch):
        n, e = x.shape[0], edge_index.shape[1]
        device = x.device
        checks = [
            ("masked", plan.masked, torch.bool, n),
            ("noise", plan.noise, torch.bool, n),
            ("noise_src", plan.noise_src, torch.long, n),
            ("edge_noise_src", plan.edge_noise_src, torch.long, e),
        ]
        for name, t, dtype, length in checks:
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"MaskPlan.{name} must be a tensor")
            if t.dtype != dtype:
                raise ValueError(f"MaskPlan.{name} must have dtype {dtype}, got {t.dtype}")
            if t.dim() != 1 or t.shape[0] != length:
                raise ValueError(f"MaskPlan.{name} must have shape [{length}], got {tuple(t.shape)}")
            if t.device != device:
                raise ValueError(f"MaskPlan.{name} is on {t.device}, inputs are on {device}")
        if (plan.noise & ~plan.masked).any():
            raise ValueError("MaskPlan.noise must be a subset of MaskPlan.masked")
        for name, src, limit in (("noise_src", plan.noise_src, n), ("edge_noise_src", plan.edge_noise_src, e)):
            if src.numel() and (src.min() < 0 or src.max() >= limit):
                raise ValueError(f"MaskPlan.{name} has indices outside [0, {limit})")
        nodes = plan.noise.nonzero().flatten()
        if (batch[plan.noise_src[nodes]] != batch[nodes]).any():
            raise ValueError("MaskPlan.noise_src must stay within the same graph")
        e_graph = batch[edge_index[0]]
        touch = plan.noise[edge_index[0]] | plan.noise[edge_index[1]]
        edges = touch.nonzero().flatten()
        if (e_graph[plan.edge_noise_src[edges]] != e_graph[edges]).any():
            raise ValueError("MaskPlan.edge_noise_src must stay within the same graph")

    def apply_mask_plan(self, x, edge_attr, edge_index, plan):
        """Encoder-side masking. Inputs are not modified in place.

        token nodes: attribute columns -> encoder node mask token (positions kept)
        noise nodes: attribute columns <- ORIGINAL attributes of noise_src (positions kept)
        edges touching a token node -> encoder edge mask token (every graph)
        edges touching only noise nodes <- ORIGINAL attributes of edge_noise_src
        """
        a = self._attr_start()
        token = plan.masked & ~plan.noise
        x_out = x.clone()
        x_out[plan.noise, a:] = x[plan.noise_src[plan.noise], a:]
        x_out[token, a:] = self.enc_node_mask_token.to(x_out.dtype)

        src, dst = edge_index[0], edge_index[1]
        hit_noise = plan.noise[src] | plan.noise[dst]
        hit_token = token[src] | token[dst]
        e_out = edge_attr.clone()
        e_out[hit_noise] = edge_attr[plan.edge_noise_src[hit_noise]]
        e_out[hit_token] = self.enc_edge_mask_token.to(e_out.dtype)
        return x_out, e_out

    def remask_with_plan(self, latent, edge_attr, edge_index, plan):
        """Decoder-side re-masking: every masked node's latent -> decoder node mask token; every
        edge touching a masked node -> decoder edge mask token."""
        m = plan.masked
        latent_out = torch.where(m[:, None], self.dec_node_mask_token.to(latent.dtype).expand_as(latent), latent)
        hit = m[edge_index[0]] | m[edge_index[1]]
        e_out = edge_attr.clone()
        e_out[hit] = self.dec_edge_mask_token.to(e_out.dtype)
        return latent_out, e_out

    def _forward_fixed(self, x, edge_index, edge_attr, batch, ptr, noise_rate, plan):
        if self.mask_rate == 0:
            if plan is not None:
                raise ValueError("mask_rate=0 reconstructs all nodes; a MaskPlan cannot be injected")
            x_in, e_in = x.clone(), edge_attr.clone()
            latent, _, _ = self.graphLatentEncoder(x_in, edge_index, e_in, batch)
            latent_dec, e_dec = latent, e_in
            recon = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        else:
            if plan is None:
                plan = self.sample_mask_plan(batch, ptr, edge_index, noise_rate)
            else:
                self.validate_mask_plan(plan, x, edge_index, batch)
            x_in, e_in = self.apply_mask_plan(x, edge_attr, edge_index, plan)
            latent, _, _ = self.graphLatentEncoder(x_in, edge_index, e_in, batch)
            latent_dec, e_dec = self.remask_with_plan(latent, e_in, edge_index, plan)
            recon = plan.masked

        output = self.graphLatentDecoder(latent_dec, x_in, ptr, x.device, edge_index, e_dec)
        if self.position_feature:
            output = torch.cat([x_in[:, : self.position_dim], output], dim=1)
        return output, latent_dec, recon

    # ------------------------------------------------------------------ legacy masking

    def _forward_legacy(self, x, edge_index, edge_attr, batch, ptr, noise_rate=0.1):
        """
        Random masking forward pass (original implementation, unchanged).

        x: Node features [num_nodes, node_dim]
        edge_index: [2, num_edges]
        edge_attr: [num_edges, edge_dim]
        batch: [num_nodes] which subgraph each node belongs to
        ptr: [batch_size+1], prefix sums for sub-graphs
        noise_rate: Probability of using random node features instead of mask token
        """
        # 1) Generate random masked indexes
        masked_indexes = self.generate_masked_indexes(ptr)

        # 2) Mask node features and edges
        #    We clone edge_attr if you want to avoid in-place changes outside
        edge_attr_processed = edge_attr.clone()
        x, edge_attr_processed = self.mask_x(
            x, ptr, masked_indexes, edge_attr_processed, edge_index, noise_rate
        )
        x = x.to(self.device)

        # 3) Encoder
        latent, _, _ = self.graphLatentEncoder(
            x, edge_index, edge_attr_processed, batch
        )

        # 4) Remask the latent embeddings
        latent, edge_attr_processed = self.remask_embeddings(
            latent, ptr, masked_indexes, edge_attr_processed, edge_index
        )
        latent = latent.to(self.device)

        # 5) Decoder
        output = self.graphLatentDecoder(
            latent, x, ptr, self.device, edge_index, edge_attr_processed
        )

        # 6) If we're using position features, insert them back into the final output
        if self.position_feature:
            output = self.concat_position_feature_back(output, x, ptr)

        return output, latent, masked_indexes


#  Downstream Task Model
class DownstreamTaskModel(nn.Module):
    """
    A downstream model that uses a pretrained GraphLatentEncoder for either
    node-level or graph-level tasks. It can freeze or unfreeze the encoder.

    Args:
        pretrained_encoder (GraphLatentEncoder): The pretrained encoder network.
        hidden_dim (int): Hidden dimension for the downstream MLP head.
        output_dim (int): Number of output classes (or 1 for regression).
        freeze_encoder (bool): Whether to freeze the encoder weights or not.
        graph_level (bool): If True, performs graph-level tasks with pooling;
                            if False, performs node-level tasks.
    """

    def __init__(
        self,
        pretrained_encoder: nn.Module,
        latent_dim: int,
        hidden_dims: list,
        output_dim: int,
        position_dim: int,
        position_feature: bool,
        freeze_encoder: bool = False,
        graph_level: bool = True,
    ):
        super(DownstreamTaskModel, self).__init__()

        # Store the encoder
        self.encoder = pretrained_encoder

        # Freeze or unfreeze encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            for param in self.encoder.parameters():
                param.requires_grad = True

        # Whether to do graph-level or node-level tasks
        self.graph_level = graph_level

        # Build downstream MLP head according to hidden_dims
        layers = []

        if position_feature:
            input_dim = latent_dim + position_dim

        else:
            input_dim = latent_dim
        self.input_dim = input_dim

        for dim in hidden_dims:
            layers.append(nn.Linear(input_dim, dim))
            layers.append(nn.ReLU())
            input_dim = dim

        # Final layer for classification/regression
        layers.append(nn.Linear(input_dim, output_dim))

        # Combine into a single sequential module
        self.downstream_head = nn.Sequential(*layers)

        self.position_feature = position_feature
        self.position_dim = position_dim

    def create_x_graph(self, node, ptr, latent):

        bs = len(ptr) - 1
        if not self.graph_level:

            x = torch.zeros(node.shape[0], self.input_dim).to(node.device)

            x[:, : self.position_dim] = node[:, : self.position_dim]

            # bug B' fix: node-level tasks give every node its own latent vector
            # (the original code copied latent[b] to every node of graph b)
            x[:, self.position_dim :] = latent
        else:
            x = torch.zeros(bs, self.input_dim).to(node.device)

            for b in range(bs):
                x[b, : self.position_dim] = node[ptr[b], : self.position_dim]
                x[b, self.position_dim :] = latent[b]
        return x

    def forward(self, x, edge_index, edge_attr, batch, ptr):
        """
        Forward pass for either node-level or graph-level classification/regression.

        Args:
            x (torch.Tensor): Node features [num_nodes, node_dim].
            edge_index (torch.Tensor): Edge indices.
            edge_attr (torch.Tensor): Edge attributes (can be None if unused).
            batch (torch.Tensor): Batch indices (for graph-level tasks).

        Returns:
            torch.Tensor: Model outputs (classification logits or regression values).
        """
        # Encode
        # The encoder returns (latent, edge_index, attention_weights) in your code
        latent, _, _ = self.encoder(x, edge_index, edge_attr, batch)

        # If graph-level, we do a global pooling across nodes in each graph
        if self.graph_level:
            latent = global_mean_pool(latent, batch)

        # if additional position feature is used, concatenate it with latent
        if self.position_feature:
            decoder_input = self.create_x_graph(x, ptr, latent)
        else:
            decoder_input = latent

        # Pass through the MLP head
        out = self.downstream_head(decoder_input)

        return out


#  Downstream Task Model
class DownstreamTaskModel_w_GM(nn.Module):
    """
    A downstream model that uses a pretrained GraphLatentEncoder for either
    node-level or graph-level tasks, now with additional ground motion inputs.

    Args:
        pretrained_encoder (GraphLatentEncoder): The pretrained encoder network.
        latent_dim (int): Dimension of the encoder's output embeddings.
        hidden_dims (List[int]): Hidden layer sizes for the MLP head.
        output_dim (int): Number of output classes (or 1 for regression).
        position_dim (int): Dimension of any position features you might have.
        position_feature (bool): Whether to use position features in the decoder input.
        ground_motion_dim (int): Dimension for each ground-motion direction.
                                 We assume you have 2 directions => total 2*ground_motion_dim input.
        freeze_encoder (bool): Whether to freeze the encoder weights.
        graph_level (bool): If True, performs graph-level tasks (with pooling).
                            If False, node-level tasks.
    """

    def __init__(
        self,
        pretrained_encoder: nn.Module,
        latent_dim: int,
        hidden_dims: list,
        output_dim: int,
        position_dim: int,
        position_feature: bool,
        freeze_encoder: bool = False,
        graph_level: bool = True,
        ground_motion_dim: int = 0,
    ):
        super(DownstreamTaskModel_w_GM, self).__init__()

        # Store the encoder
        self.encoder = pretrained_encoder

        # Freeze or unfreeze encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            for param in self.encoder.parameters():
                param.requires_grad = True

        self.graph_level = graph_level
        self.position_feature = position_feature
        self.position_dim = position_dim

        # We have two ground-motion directions, each of dimension ground_motion_dim
        # => total ground motion dimension = 2 * ground_motion_dim
        self.total_gm_dim = 2 * ground_motion_dim

        # Build the input dimension for the MLP head
        # If position_feature is True, we also have position_dim
        # plus the latent_dim from the encoder.
        # We'll add the ground motion dimension as well.
        if position_feature:
            self.input_dim = latent_dim + position_dim + self.total_gm_dim
        else:
            self.input_dim = latent_dim + self.total_gm_dim

        # Build downstream MLP head according to hidden_dims
        layers = []
        curr_in = self.input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(curr_in, dim))
            layers.append(nn.ReLU())
            curr_in = dim

        # Final layer for classification/regression
        layers.append(nn.Linear(curr_in, output_dim))

        # Combine into a single sequential module
        self.downstream_head = nn.Sequential(*layers)

    def create_x_graph(self, node, ptr, latent, ground_motion):
        """
        Create an input for the MLP that concatenates:
          - position features (optional)
          - the graph-level latent vector
          - ground motion data
        This function is used if you want to pass separate node-level data
        in a node-level scenario. For graph-level, we might do it differently.
        """
        bs = len(ptr) - 1  # number of graphs in the batch
        device = node.device

        # ground_motion shape assumption: [bs, 2, ground_motion_dim]
        # We'll flatten it to [bs, 2*ground_motion_dim]
        # gm_flat = ground_motion.view(bs, -1)  # shape [bs, total_gm_dim]
        for i in range(bs):
            gm = torch.cat([ground_motion[i, :, 0], ground_motion[i, :, 1]], dim=0)

            if i == 0:
                gm_flat = gm.unsqueeze(0)
            else:
                gm_flat = torch.cat([gm_flat, gm.unsqueeze(0)], dim=0)

        if not self.graph_level:
            # Node-level: We'll replicate ground motion + latent for each node in the sub-graph
            x_out = torch.zeros(node.shape[0], self.input_dim, device=device)

            # Put position features if needed
            if self.position_feature:
                x_out[:, : self.position_dim] = node[:, : self.position_dim]

            # For each graph in the batch:
            for b in range(bs):
                start, end = ptr[b].item(), ptr[b + 1].item()
                num_nodes = end - start
                # latent[b] is shape [latent_dim]
                # gm_flat[b] is shape [total_gm_dim]
                # We combine them along dimension=0 => [latent_dim + total_gm_dim]
                gm_flat_rep = gm_flat[b].repeat(
                    num_nodes, 1
                )  # shape [num_nodes, total_gm_dim]
                combined_vec = torch.cat(
                    [latent[start:end, :], gm_flat_rep], dim=1
                )  # shape [num_nodes, latent_dim + total_gm_dim]
                if self.position_feature:
                    # place combined_vec starting from position_dim
                    x_out[start:end, self.position_dim :] = combined_vec
                else:
                    # place from 0
                    x_out[start:end, :] = combined_vec

            return x_out
        else:
            # Graph-level: We'll have exactly 'bs' rows: one per graph
            x_out = torch.zeros(bs, self.input_dim, device=device)

            for b in range(bs):
                if self.position_feature:
                    # copy the first node's position features into x_out
                    x_out[b, : self.position_dim] = node[ptr[b], : self.position_dim]
                    # then place [latent, ground_motion] after position
                    x_out[b, self.position_dim :] = torch.cat(
                        [latent[b], gm_flat[b]], dim=0
                    )
                else:
                    x_out[b, :] = torch.cat([latent[b], gm_flat[b]], dim=0)

            return x_out

    def forward(self, x, edge_index, edge_attr, batch, ptr, ground_motion):
        """
        Forward pass with ground_motion input.

        Args:
            x (torch.Tensor): Node features [num_nodes, node_dim].
            edge_index (torch.Tensor): Edge indices.
            edge_attr (torch.Tensor): Edge attributes (can be None if unused).
            batch (torch.Tensor): Batch indices (for graph-level tasks).
            ptr (torch.Tensor): Prefix sums array for sub-graphs.
            ground_motion (torch.Tensor): shape [bs, 2, gm_dim]
                i.e., for each graph in the batch, we have 2 directions,
                each of dimension gm_dim.

        Returns:
            torch.Tensor: Model outputs (classification logits or regression values).
        """
        # 1) Encode the graph to get latent embeddings
        latent, _, _ = self.encoder(x, edge_index, edge_attr, batch)

        # 2) If graph-level, do global pooling over nodes
        if self.graph_level:
            latent = global_mean_pool(latent, batch)

        # 3) Construct the input to the MLP head,
        #    concatenating latent + ground motion (+ position if position_feature).
        decoder_input = self.create_x_graph(x, ptr, latent, ground_motion)

        # 4) Pass through the MLP head
        out = self.downstream_head(decoder_input)

        return out


class DownstreamTaskModel_w_GM_features(nn.Module):
    """
    A downstream model that uses a pretrained GraphLatentEncoder for either
    node-level or graph-level tasks, now with additional ground motion inputs.

    Args:
        pretrained_encoder (GraphLatentEncoder): The pretrained encoder network.
        latent_dim (int): Dimension of the encoder's output embeddings.
        hidden_dims (List[int]): Hidden layer sizes for the MLP head.
        output_dim (int): Number of output classes (or 1 for regression).
        position_dim (int): Dimension of any position features you might have.
        position_feature (bool): Whether to use position features in the decoder input.
        ground_motion_dim (int): Dimension for each ground-motion direction.
                                 We assume you have 2 directions => total 2*ground_motion_dim input.
        freeze_encoder (bool): Whether to freeze the encoder weights.
        graph_level (bool): If True, performs graph-level tasks (with pooling).
                            If False, node-level tasks.
    """

    def __init__(
        self,
        pretrained_encoder: nn.Module,
        latent_dim: int,
        hidden_dims: list,
        output_dim: int,
        position_dim: int,
        position_feature: bool,
        freeze_encoder: bool = False,
        graph_level: bool = True,
        ground_motion_feature_dim: int = 0,
    ):
        super(DownstreamTaskModel_w_GM_features, self).__init__()

        # Store the encoder
        self.encoder = pretrained_encoder

        # Freeze or unfreeze encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            for param in self.encoder.parameters():
                param.requires_grad = True

        self.graph_level = graph_level
        self.position_feature = position_feature
        self.position_dim = position_dim

        self.total_gm_dim = ground_motion_feature_dim

        # Build the input dimension for the MLP head
        # If position_feature is True, we also have position_dim
        # plus the latent_dim from the encoder.
        # We'll add the ground motion dimension as well.
        if position_feature:

            self.input_dim = latent_dim + position_dim + self.total_gm_dim

            # graph level tasks ignore local position features
            if self.graph_level:
                self.input_dim = self.input_dim - 3
        else:
            self.input_dim = latent_dim + self.total_gm_dim

        # Build downstream MLP head according to hidden_dims
        layers = []
        curr_in = self.input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(curr_in, dim))
            layers.append(nn.ReLU())
            curr_in = dim

        # Final layer for classification/regression
        layers.append(nn.Linear(curr_in, output_dim))

        # Combine into a single sequential module
        self.downstream_head = nn.Sequential(*layers)

    def create_x_graph(self, node, ptr, latent, ground_motion_features):
        """
        Create an input for the MLP that concatenates:
          - position features (optional)
          - the graph-level latent vector
          - ground motion data
        This function is used if you want to pass separate node-level data
        in a node-level scenario. For graph-level, we might do it differently.
        """
        bs = len(ptr) - 1  # number of graphs in the batch
        device = node.device

        if not self.graph_level:
            # Node-level: We'll replicate ground motion + latent for each node in the sub-graph
            x_out = torch.zeros(node.shape[0], self.input_dim, device=device)

            # Put position features if needed
            if self.position_feature:
                x_out[:, : self.position_dim] = node[:, : self.position_dim]

            # For each graph in the batch:
            for b in range(bs):
                start, end = ptr[b].item(), ptr[b + 1].item()
                num_nodes = end - start
                # latent[b] is shape [latent_dim]
                # gm_flat[b] is shape [total_gm_dim]
                # We combine them along dimension=0 => [latent_dim + total_gm_dim]
                gm_features_rep = ground_motion_features[b].repeat(
                    num_nodes, 1
                )  # shape [num_nodes, total_gm_dim]
                combined_vec = torch.cat(
                    [latent[start:end, :], gm_features_rep], dim=1
                )  # shape [num_nodes, latent_dim + total_gm_dim]
                if self.position_feature:
                    # place combined_vec starting from position_dim
                    x_out[start:end, self.position_dim :] = combined_vec
                else:
                    # place from 0
                    x_out[start:end, :] = combined_vec

            return x_out
        else:
            # Graph-level: We'll have exactly 'bs' rows: one per graph
            x_out = torch.zeros(bs, self.input_dim, device=device)

            for b in range(bs):
                if self.position_feature:
                    # copy the first node's position features into x_out
                    x_out[b, : self.position_dim - 3] = node[
                        ptr[b], : self.position_dim - 3
                    ]
                    # then place [latent, ground_motion] after position
                    x_out[b, self.position_dim - 3 :] = torch.cat(
                        [latent[b], ground_motion_features[b]], dim=0
                    )
                else:
                    x_out[b, :] = torch.cat(
                        [latent[b], ground_motion_features[b]], dim=0
                    )

            return x_out

    def forward(self, x, edge_index, edge_attr, batch, ptr, ground_motion_features):
        """
        Forward pass with ground_motion input.

        Args:
            x (torch.Tensor): Node features [num_nodes, node_dim].
            edge_index (torch.Tensor): Edge indices.
            edge_attr (torch.Tensor): Edge attributes (can be None if unused).
            batch (torch.Tensor): Batch indices (for graph-level tasks).
            ptr (torch.Tensor): Prefix sums array for sub-graphs.
            ground_motion (torch.Tensor): shape [bs, 2, gm_dim]
                i.e., for each graph in the batch, we have 2 directions,
                each of dimension gm_dim.

        Returns:
            torch.Tensor: Model outputs (classification logits or regression values).
        """
        # 1) Encode the graph to get latent embeddings
        latent, _, _ = self.encoder(x, edge_index, edge_attr, batch)

        # 2) If graph-level, do global pooling over nodes
        if self.graph_level:
            latent = global_mean_pool(latent, batch)

        # 3) Construct the input to the MLP head,
        #    concatenating latent + ground motion (+ position if position_feature).
        decoder_input = self.create_x_graph(x, ptr, latent, ground_motion_features)

        # 4) Pass through the MLP head
        out = self.downstream_head(decoder_input)

        return out


class DownstreamTaskModel_w_Load(nn.Module):
    """
    A downstream model that uses a pretrained GraphLatentEncoder for either
    node-level or graph-level tasks, now with additional ground motion inputs.

    Args:
        pretrained_encoder (GraphLatentEncoder): The pretrained encoder network.
        latent_dim (int): Dimension of the encoder's output embeddings.
        hidden_dims (List[int]): Hidden layer sizes for the MLP head.
        output_dim (int): Number of output classes (or 1 for regression).
        position_dim (int): Dimension of any position features you might have.
        position_feature (bool): Whether to use position features in the decoder input.
        freeze_encoder (bool): Whether to freeze the encoder weights.
        graph_level (bool): If True, performs graph-level tasks (with pooling).
                            If False, node-level tasks.
        Load_dim (int): Dimension for each load direction.
                                    We assume 2 directions => total 2*Load_dim input.
    """

    def __init__(
        self,
        pretrained_encoder: nn.Module,
        latent_dim: int,
        hidden_dims: list,
        output_dim: int,
        position_dim: int,
        position_feature: bool,
        freeze_encoder: bool = False,
        graph_level: bool = True,
        load_dim: int = 2,
    ):
        super(DownstreamTaskModel_w_Load, self).__init__()

        # Store the encoder
        self.encoder = pretrained_encoder

        # Freeze or unfreeze encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            for param in self.encoder.parameters():
                param.requires_grad = True

        self.graph_level = graph_level
        self.position_feature = position_feature
        self.position_dim = position_dim

        self.total_load_dim = load_dim

        # Build the input dimension for the MLP head
        # If position_feature is True, we also have position_dim
        # plus the latent_dim from the encoder.
        # We'll add the ground motion dimension as well.
        if position_feature:

            self.input_dim = latent_dim + position_dim + self.total_load_dim

            # graph level tasks ignore local position features
            if self.graph_level:
                self.input_dim = self.input_dim - 3
        else:
            self.input_dim = latent_dim + self.total_load_dim

        # Build downstream MLP head according to hidden_dims
        layers = []
        curr_in = self.input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(curr_in, dim))
            layers.append(nn.ReLU())
            curr_in = dim

        # Final layer for classification/regression
        layers.append(nn.Linear(curr_in, output_dim))

        # Combine into a single sequential module
        self.downstream_head = nn.Sequential(*layers)

    def create_x_graph(self, node, ptr, latent, load):
        """
        Create an input for the MLP that concatenates:
          - position features (optional)
          - the graph-level latent vector
          - load
        This function is used if you want to pass separate node-level data
        in a node-level scenario. For graph-level, we might do it differently.
        """
        bs = len(ptr) - 1  # number of graphs in the batch
        device = node.device

        if not self.graph_level:
            # Node-level: We'll replicate ground motion + latent for each node in the sub-graph
            x_out = torch.zeros(node.shape[0], self.input_dim, device=device)

            # Put position features if needed
            if self.position_feature:
                x_out[:, : self.position_dim] = node[:, : self.position_dim]

            # For each graph in the batch:
            for b in range(bs):
                start, end = ptr[b].item(), ptr[b + 1].item()
                num_nodes = end - start
                # latent[b] is shape [latent_dim]
                # gm_flat[b] is shape [total_gm_dim]
                # We combine them along dimension=0 => [latent_dim + total_load_dim]
                load_rep = load[b].repeat(
                    num_nodes, 1
                )  # shape [num_nodes, total_load_dim]
                combined_vec = torch.cat(
                    [latent[start:end, :], load_rep], dim=1
                )  # shape [num_nodes, latent_dim + total_gm_dim]
                if self.position_feature:
                    # place combined_vec starting from position_dim
                    x_out[start:end, self.position_dim :] = combined_vec
                else:
                    # place from 0
                    x_out[start:end, :] = combined_vec

            return x_out
        else:
            # Graph-level: We'll have exactly 'bs' rows: one per graph
            x_out = torch.zeros(bs, self.input_dim, device=device)

            for b in range(bs):
                if self.position_feature:
                    # copy the first node's position features into x_out
                    x_out[b, : self.position_dim - 3] = node[
                        ptr[b], : self.position_dim - 3
                    ]
                    # then place [latent, ground_motion] after position
                    x_out[b, self.position_dim - 3 :] = torch.cat(
                        [latent[b], load[b]], dim=0
                    )
                else:
                    x_out[b, :] = torch.cat([latent[b], load[b]], dim=0)

            return x_out

    def forward(self, x, edge_index, edge_attr, batch, ptr, load):
        """
        Forward pass with ground_motion input.

        Args:
            x (torch.Tensor): Node features [num_nodes, node_dim].
            edge_index (torch.Tensor): Edge indices.
            edge_attr (torch.Tensor): Edge attributes (can be None if unused).
            batch (torch.Tensor): Batch indices (for graph-level tasks).
            ptr (torch.Tensor): Prefix sums array for sub-graphs.
            load (torch.Tensor): shape [bs, 1, total_load_dim]
                i.e., for each graph in the batch, we have 2 directions,
                each of dimension gm_dim.

        Returns:
            torch.Tensor: Model outputs (classification logits or regression values).
        """
        # 1) Encode the graph to get latent embeddings
        latent, _, _ = self.encoder(x, edge_index, edge_attr, batch)

        # 2) If graph-level, do global pooling over nodes
        if self.graph_level:
            latent = global_mean_pool(latent, batch)

        # 3) Construct the input to the MLP head,
        #    concatenating latent + ground motion (+ position if position_feature).
        decoder_input = self.create_x_graph(x, ptr, latent, load)

        # 4) Pass through the MLP head
        out = self.downstream_head(decoder_input)

        return out
