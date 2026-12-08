import torch
from torch_geometric.loader import DataLoader
from .normalization import *
from .accuracy import *
from .utils import *
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import pandas as pd
from torch_geometric.nn import global_mean_pool


def visualize_graph_embedding(
    model, ckpt_dir, dataset, dataset_name, norm_dict, batch_size
):
    print(f"Visualizing {dataset_name} graph embedding tsne......")
    # Make directory
    save_dir = (
        ckpt_dir / dataset_name / "graph_embedding_tsne"
    )  # /train/graph_embedding_tsne/period.png
    save_dir.mkdir(parents=True, exist_ok=True)
    graph_embedding_folder = save_dir / "graph_embedding"
    graph_embedding_folder.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    loader = DataLoader(dataset, batch_size=batch_size)
    model.eval()
    graph_embedding = torch.tensor([]).to(device)

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            node_latent, _, _ = model.graphLatentEncoder(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch
            )
            graph_latent = global_mean_pool(node_latent, batch.batch)
            graph_embedding = torch.cat([graph_embedding, graph_latent], dim=0)

    graph_embedding = graph_embedding.cpu().numpy()

    first_period = np.array([])
    second_period = np.array([])
    third_period = np.array([])

    for graph in dataset:
        first_period_small = np.array([graph.y[0, 0].item()]) * norm_dict["period"][1]
        first_period = np.concatenate([first_period, first_period_small], axis=0)

        second_period_small = np.array([graph.y[0, 1].item()]) * norm_dict["period"][1]
        second_period = np.concatenate([second_period, second_period_small], axis=0)

        third_period_small = np.array([graph.y[0, 2].item()]) * norm_dict["period"][1]
        third_period = np.concatenate([third_period, third_period_small], axis=0)

    # tsne
    def plot_TSNE(tsne, label, color, name):

        plt.figure(figsize=(10, 10), facecolor="w")
        plt.scatter(tsne[:, 0], tsne[:, 1], c=label, s=100, alpha=0.75, cmap="viridis")
        plt.xticks([])
        plt.yticks([])
        cbar = plt.colorbar()
        cbar.set_label(
            color,
            size=15,
        )
        plt.savefig(graph_embedding_folder / f"{name}.png")
        plt.close()

    tsne = TSNE(
        n_components=2, init="random", perplexity=50, n_iter=1000
    ).fit_transform(graph_embedding)

    plot_TSNE(tsne, first_period, color="first mode period", name="first_mode_period")
    plot_TSNE(
        tsne, second_period, color="second mode period", name="second_mode_period"
    )
    plot_TSNE(tsne, third_period, color="third mode period", name="third_mode_period")


def visualize_node_embedding(
    model, ckpt_dir, dataset, dataset_name, norm_dict, batch_size
):
    print(f"Visualizing {dataset_name} --  node embedding tsne......")
    # Make directory
    save_dir = (
        ckpt_dir / dataset_name / "graph_embedding_tsne"
    )  # /train/graph_embedding_tsne/period.png
    save_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    loader = DataLoader(dataset, batch_size=batch_size)
    model.eval()
    node_embedding = torch.tensor([]).to(device)

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            x, _, _ = model.graphLatentEncoder(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch
            )
            node_embedding = torch.cat([node_embedding, x], dim=0)

    node_embedding = node_embedding.cpu().numpy()

    label1 = np.array([])
    label2 = np.array([])
    label3 = np.array([])
    fcx = np.array([])
    fcy = np.array([])
    fcz = np.array([])
    bx = np.array([])
    by = np.array([])
    bz = np.array([])
    dx = np.array([])
    dy = np.array([])
    dz = np.array([])
    lengthx = np.array([])
    lengthy = np.array([])
    lengthz = np.array([])
    Mnx = np.array([])
    Mny = np.array([])
    Mnz = np.array([])
    momBx = np.array([])
    momBy = np.array([])
    momBz = np.array([])

    for graph in dataset:
        # take every nodes in the graph
        label1_small = (
            np.array([graph.x[i, 0].item() for i in range(len(graph.x))])
            * norm_dict["grid_num"][1]
            - 1
        )
        label1 = np.concatenate([label1, label1_small], axis=0)
        label2_small = (
            np.array([graph.x[i, 1].item() for i in range(len(graph.x))])
            * norm_dict["grid_num"][1]
            - 1
        )
        label2 = np.concatenate([label2, label2_small], axis=0)
        label3_small = (
            np.array([graph.x[i, 2].item() for i in range(len(graph.x))])
            * norm_dict["grid_num"][1]
            - 1
        )
        label3 = np.concatenate([label3, label3_small], axis=0)

        fcx_small = (
            np.array([graph.x[i, 7].item() for i in range(len(graph.x))])
            * norm_dict["fc"][1]
        )
        fcx = np.concatenate([fcx, fcx_small], axis=0)

        fcy_small = (
            np.array([graph.x[i, 29].item() for i in range(len(graph.x))])
            * norm_dict["fc"][1]
        )
        fcy = np.concatenate([fcy, fcy_small], axis=0)

        fcz_small = (
            np.array([graph.x[i, 51].item() for i in range(len(graph.x))])
            * norm_dict["fc"][1]
        )
        fcz = np.concatenate([fcz, fcz_small], axis=0)

        bx_small = (
            np.array([graph.x[i, 8].item() for i in range(len(graph.x))])
            * norm_dict["b"][1]
        )
        bx = np.concatenate([bx, bx_small], axis=0)

        by_small = (
            np.array([graph.x[i, 30].item() for i in range(len(graph.x))])
            * norm_dict["b"][1]
        )
        by = np.concatenate([by, by_small], axis=0)

        bz_small = (
            np.array([graph.x[i, 52].item() for i in range(len(graph.x))])
            * norm_dict["b"][1]
        )
        bz = np.concatenate([bz, bz_small], axis=0)

        dx_small = (
            np.array([graph.x[i, 9].item() for i in range(len(graph.x))])
            * norm_dict["d"][1]
        )
        dx = np.concatenate([dx, dx_small], axis=0)

        dy_small = (
            np.array([graph.x[i, 31].item() for i in range(len(graph.x))])
            * norm_dict["d"][1]
        )
        dy = np.concatenate([dy, dy_small], axis=0)

        dz_small = (
            np.array([graph.x[i, 53].item() for i in range(len(graph.x))])
            * norm_dict["d"][1]
        )
        dz = np.concatenate([dz, dz_small], axis=0)

        lengthx_small = (
            np.array([graph.x[i, 10].item() for i in range(len(graph.x))])
            * norm_dict["elem_length"][1]
        )
        lengthx = np.concatenate([lengthx, lengthx_small], axis=0)

        lengthy_small = (
            np.array([graph.x[i, 32].item() for i in range(len(graph.x))])
            * norm_dict["elem_length"][1]
        )
        lengthy = np.concatenate([lengthy, lengthy_small], axis=0)

        lengthz_small = (
            np.array([graph.x[i, 54].item() for i in range(len(graph.x))])
            * norm_dict["elem_length"][1]
        )
        lengthz = np.concatenate([lengthz, lengthz_small], axis=0)

        Mnx_small = (
            np.array([graph.x[i, 11].item() for i in range(len(graph.x))])
            * norm_dict["Mn"][1]
        )
        Mnx = np.concatenate([Mnx, Mnx_small], axis=0)

        Mny_small = (
            np.array([graph.x[i, 33].item() for i in range(len(graph.x))])
            * norm_dict["Mn"][1]
        )
        Mny = np.concatenate([Mny, Mny_small], axis=0)

        Mnz_small = (
            np.array([graph.x[i, 55].item() for i in range(len(graph.x))])
            * norm_dict["Mn"][1]
        )
        Mnz = np.concatenate([Mnz, Mnz_small], axis=0)

        momBx_small = (
            np.array([graph.x[i, 13].item() for i in range(len(graph.x))])
            * norm_dict["Mn"][1]
        )
        momBx = np.concatenate([momBx, momBx_small], axis=0)

        momBy_small = (
            np.array([graph.x[i, 35].item() for i in range(len(graph.x))])
            * norm_dict["Mn"][1]
        )
        momBy = np.concatenate([momBy, momBy_small], axis=0)

        momBz_small = (
            np.array([graph.x[i, 57].item() for i in range(len(graph.x))])
            * norm_dict["Mn"][1]
        )
        momBz = np.concatenate([momBz, momBz_small], axis=0)

    def filter_0(label, tsne):
        index = np.where(label >= 1e-2)
        label_filtered = deepcopy(label)[index]
        tsne_filtered = deepcopy(tsne)[index]
        return label_filtered, tsne_filtered

    def filter_z_less_than_1000(label, tsne):
        index = np.where(label > 1000)
        label_filtered = deepcopy(label)[index]
        tsne_filtered = deepcopy(tsne)[index]
        return label_filtered, tsne_filtered

    def plot_TSNE(tsne, label, color, name):
        node_embedding_folder = save_dir / "node_embedding"
        node_embedding_folder.mkdir(parents=True, exist_ok=True)

        label_filtered, tsne_filtered = filter_0(label, tsne)

        if name == "length_z":
            label_filtered, tsne_filtered = filter_z_less_than_1000(label, tsne)

        plt.figure(figsize=(10, 10), facecolor="w")
        plt.scatter(
            tsne_filtered[:, 0],
            tsne_filtered[:, 1],
            c=label_filtered,
            s=100,
            alpha=0.75,
            cmap="viridis",
        )
        plt.xticks([])
        plt.yticks([])
        cbar = plt.colorbar()
        cbar.set_label(
            color,
            size=15,
        )
        plt.savefig(node_embedding_folder / f"{name}.png")
        plt.close()

    tsne = TSNE(
        n_components=2, init="random", perplexity=50, n_iter=1000
    ).fit_transform(node_embedding)

    plot_TSNE(tsne, label1, color="X span number", name="x_span_num")
    plot_TSNE(tsne, label3, color="Story number", name="story_num")
    plot_TSNE(tsne, label2, color="y span number", name="y_span_num")

    plot_TSNE(tsne, fcx, color="fc x", name="fc_x")
    plot_TSNE(tsne, bx, color="b x", name="b_x")
    plot_TSNE(tsne, dx, color="d x", name="d_x")
    plot_TSNE(tsne, lengthx, color="length x", name="length_x")
    plot_TSNE(tsne, Mnx, color="Mn x ", name="Mn_x")
    plot_TSNE(tsne, momBx, color="MomB x", name="momB_x")

    plot_TSNE(tsne, fcy, color="fc y", name="fc_y")
    plot_TSNE(tsne, by, color="b y", name="b_y")
    plot_TSNE(tsne, dy, color="d y", name="d_y")
    plot_TSNE(tsne, lengthy, color="length y", name="length_y")
    plot_TSNE(tsne, Mny, color="Mn y", name="Mn_y")
    plot_TSNE(tsne, momBy, color="MomB y", name="momB_y")

    plot_TSNE(tsne, fcz, color="fc z", name="fc_z")
    plot_TSNE(tsne, bz, color="b z", name="b_z")
    plot_TSNE(tsne, dz, color="d z", name="d_z")
    plot_TSNE(tsne, lengthz, color="length z", name="length_z")
    plot_TSNE(tsne, Mnz, color="Mn z", name="Mn_z")
    plot_TSNE(tsne, momBz, color="MomB z", name="momB_z")


def output_and_truth_2_csv(
    out, y, ckpt_dir, dataset_name, test_num, norm_dict, position_feature, position_dim
):
    out = out.cpu()
    y = y.cpu()
    cols = []
    for count in range(len(out)):
        cols.append(f"out{count}")
        cols.append(f"y{count}")

    df = pd.DataFrame(columns=cols)

    if position_feature:
        # concat zero values in front of the output
        out = torch.cat((y[:, :position_dim], out[:, position_dim:]), dim=1)

    out = out.numpy()
    y = y.numpy()

    out = denormalize(out, norm_dict)
    y = denormalize(y, norm_dict)

    for i in range(len(out)):

        df[f"out{i}"] = out[i]
        df[f"y{i}"] = y[i]

    save_dir = ckpt_dir / f"output_and_truth{test_num}.csv"
    df.to_csv(save_dir, index=False)


def output_and_truth_Static_2_csv(
    out, y, ckpt_dir, dataset_name, test_num, norm_dict, position_feature, position_dim
):
    cols = []
    target_num = out.shape[1]
    for count in range(target_num):
        cols.append(f"out{count}")
        cols.append(f"y{count}")

    df = pd.DataFrame(columns=cols)

    out = out.cpu().numpy()
    y = y.cpu().numpy()

    out = denormalize_Static_y(out, norm_dict)
    y = denormalize_Static_y(y, norm_dict)
    for i in range(target_num):

        df[f"out{i}"] = out[:, i]
        df[f"y{i}"] = y[:, i]

    save_dir = ckpt_dir / f"output_and_truth{test_num}.csv"
    df.to_csv(save_dir, index=False)


# Plot reconstrcuction
def plot_reconstruction(
    model,
    ckpt_dir,
    dataset,
    dataset_name,
    norm_dict,
    index,
    position_feature,
    position_dim,
    expand_x=None,
):
    # expand_x: optional map from a reduced node layout back to the 73-column one
    # (Utils.feature_layout.expand_node_features) before denormalising
    if expand_x is None:
        expand_x = lambda t: t  # noqa: E731
    print(
        f"Visualizing {dataset_name} -- structure_{index} -- section predictions......"
    )
    save_dir = ckpt_dir / dataset_name / f"structure_{index}"
    save_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    g = dataset[index]
    loader = DataLoader([g], batch_size=1)
    batch = next(iter(loader))
    batch = g.clone().to(device)
    batch.ptr = torch.tensor([0, batch.x.shape[0]]).to(device)
    batch.sampled_index = [batch.sampled_index]
    batch.batch = torch.zeros(batch.x.shape[0], dtype=torch.int64).to(device)
    model.eval()

    true_x = denormalize(expand_x(batch.x), norm_dict)
    x_denorm = denormalize_x(batch.x[:, :6], norm_dict)
    x_coord = x_denorm[:, 3].cpu().numpy()
    y_coord = x_denorm[:, 4].cpu().numpy()
    z_coord = x_denorm[:, 5].cpu().numpy()

    b_true = batch.edge_attr[:, 2].cpu().numpy()
    d_true = batch.edge_attr[:, 3].cpu().numpy()
    column_max, column_min = 150, 90
    beam_b_max, beam_b_min = 80, 55
    beam_d_max, beam_d_min = 100, 75
    col_scale = column_max**2 - column_min**2 + 10
    beam_scale = beam_b_max * beam_d_max - beam_b_min * beam_d_min + 10

    beam_edges = [
        z_coord[batch.edge_index[0, e]] == z_coord[batch.edge_index[1, e]]
        for e in range(batch.edge_index.size(1))
    ]
    col_raw = (
        b_true * column_max * d_true * column_max - column_min**2 + 10
    ) / col_scale
    beam_raw = (
        b_true * column_max * d_true * column_max - beam_b_min * beam_d_min + 10
    ) / beam_scale
    # both gradients now map into 0.2-0.8 range for consistency
    col_mapped = np.clip(0.2 + 0.6 * col_raw, 0.2, 0.8)
    beam_mapped = np.clip(0.2 + 0.6 * beam_raw, 0.2, 0.8)

    # column colors remain blue gradient
    col_edge_color = [
        (col_mapped[i], col_mapped[i], 1) if b_true[i] > 0 else (0.8, 0.8, 1)
        for i in range(len(b_true))
    ]
    # beams use red gradient within 0.2-0.8
    beam_edge_color = [
        (beam_mapped[i], 0.75, beam_mapped[i]) if b_true[i] > 0 else (0.8, 0.75, 0.8)
        for i in range(len(b_true))
    ]
    col_edge_color = np.array(col_edge_color)
    beam_edge_color = np.array(beam_edge_color)

    edge_pos = np.array(
        [
            (
                (x_coord[u] + x_coord[v]) / 2,
                (y_coord[u] + y_coord[v]) / 2,
                (z_coord[u] + z_coord[v]) / 2,
                x_coord[v],
                y_coord[v],
                z_coord[v],
            )
            for u, v in batch.edge_index.T
        ]
    )

    fig = plt.figure(figsize=(16, 10))
    ax1 = fig.add_subplot(132, projection="3d", facecolor="w")
    ax1.set_axis_off()
    ax1.scatter(x_coord, y_coord, z_coord, color="black", s=10)
    for pos, is_beam, c in zip(edge_pos, beam_edges, beam_edge_color):
        xx, yy, zz = [pos[0], pos[3]], [pos[1], pos[4]], [pos[2], pos[5]]
        ax1.plot(xx, yy, zz, c=c, linewidth=3)
    for pos, is_beam, c in zip(edge_pos, beam_edges, col_edge_color):
        if not is_beam:
            xx, yy, zz = [pos[0], pos[3]], [pos[1], pos[4]], [pos[2], pos[5]]
            ax1.plot(xx, yy, zz, c=c, linewidth=3)

    noise_rate = 0.0
    with torch.no_grad():
        output, latent, masked_index = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch,
            batch.ptr,
            noise_rate,
        )
    if isinstance(masked_index, torch.Tensor):
        # masking="fixed" returns a bool mask; convert to per-graph local indices
        masked_index = [masked_index.nonzero().flatten().tolist()]

    ax2 = fig.add_subplot(131, projection="3d", facecolor="w")
    ax2.set_axis_off()
    ax2.scatter(x_coord, y_coord, z_coord, color="black", s=10)
    ax2.scatter(
        x_coord[masked_index],
        y_coord[masked_index],
        z_coord[masked_index],
        color="lightgray",
        s=12,
    )
    for pos, is_beam, c in zip(edge_pos, beam_edges, beam_edge_color):
        xx, yy, zz = [pos[0], pos[3]], [pos[1], pos[4]], [pos[2], pos[5]]
        ax2.plot(xx, yy, zz, c=c, linewidth=3)
    for pos, is_beam, c in zip(edge_pos, beam_edges, col_edge_color):
        if not is_beam:
            xx, yy, zz = [pos[0], pos[3]], [pos[1], pos[4]], [pos[2], pos[5]]
            ax2.plot(xx, yy, zz, c=c, linewidth=3)

        # Plot reconstructed node scatter
    ax3 = fig.add_subplot(133, projection="3d", facecolor="w")
    ax3.set_axis_off()
    ax3.scatter(x_coord, y_coord, z_coord, color="black", s=10)

    # --- Reconstructed Structure: draw full original edges then predictions ---
    # 1) Draw all original beam edges
    for pos, is_beam, c in zip(edge_pos, beam_edges, beam_edge_color):
        if is_beam:
            xx, yy, zz = [pos[0], pos[3]], [pos[1], pos[4]], [pos[2], pos[5]]
            ax3.plot(xx, yy, zz, c=c, linewidth=3)

    # Model predictions: overlay beam predictions for masked nodes
    section_info_dim = 11  # or 11 as defined above
    pred_x = denormalize(expand_x(output), norm_dict).cpu().numpy()
    for node in masked_index[0]:
        x_co, y_co, z_co = x_coord[node], y_coord[node], z_coord[node]
        for i, face in zip([0, 1, 2, 3], ["x_n", "x_p", "y_n", "y_p"]):
            start = 7 + i * section_info_dim
            pred_b = pred_x[node, start + 1]
            pred_d = pred_x[node, start + 2]
            true_b = true_x[node, start + 1]
            true_d = true_x[node, start + 2]

            if true_b == 0 and true_d == 0:
                continue

            raw = (pred_b * pred_d - beam_b_min * beam_d_min + 10) / beam_scale
            m = np.clip(0.2 + 0.6 * raw, 0.2, 0.8)
            # plot the predicted section
            if face == "x_n":
                xx = [x_co - 1 / 2, x_co]
                yy = [y_co, y_co]
                zz = [z_co, z_co]
            elif face == "x_p":
                xx = [x_co, x_co + 1 / 2]
                yy = [y_co, y_co]
                zz = [z_co, z_co]
            elif face == "y_n":
                xx = [x_co, x_co]
                yy = [y_co - 1 / 2, y_co]
                zz = [z_co, z_co]
            elif face == "y_p":
                xx = [x_co, x_co]
                yy = [y_co, y_co + 1 / 2]
                zz = [z_co, z_co]

            ax3.plot(xx, yy, zz, c=(m, 0.75, m), linewidth=3.1)
            ax2.plot(xx, yy, zz, c="lightgray", linewidth=3.1)

    # 2) Draw all original column edges
    for pos, is_beam, c in zip(edge_pos, beam_edges, col_edge_color):
        if not is_beam:
            xx, yy, zz = [pos[0], pos[3]], [pos[1], pos[4]], [pos[2], pos[5]]
            ax3.plot(xx, yy, zz, c=c, linewidth=3)

    # Model predictions: overlay column predictions for masked nodes
    for node in masked_index[0]:
        x_co, y_co, z_co = x_coord[node], y_coord[node], z_coord[node]
        for j, face in zip([4, 5], ["z_n", "z_p"]):
            start = 7 + j * section_info_dim
            pred_b = pred_x[node, start + 1]
            pred_d = pred_x[node, start + 2]

            true_b = true_x[node, start + 1]
            true_d = true_x[node, start + 2]

            if true_b == 0 and true_d == 0:
                # print(f'no section info for node {node} in face {face}')
                continue

            raw = (pred_b * pred_d - column_min**2 + 10) / col_scale
            m = np.clip(0.2 + 0.6 * raw, 0.2, 0.8)
            if face == "z_n":
                xx = [x_co, x_co]
                yy = [y_co, y_co]
                zz = [z_co - 1 / 2, z_co]
            elif face == "z_p":
                xx = [x_co, x_co]
                yy = [y_co, y_co]
                zz = [z_co, z_co + 1 / 2]
            ax3.plot(xx, yy, zz, c=(m, m, 1), linewidth=3.1)
            ax2.plot(xx, yy, zz, c="lightgray", linewidth=3.1)

    # change the view init
    ax1.view_init(elev=10, azim=30)
    ax2.view_init(elev=10, azim=30)
    ax3.view_init(elev=10, azim=30)

    # write same node to edge plotting for loop for the middle plot
    ax1.set_title("Original Structure")
    ax2.set_title("Masked Structure")
    ax3.set_title("Reconstructed Structure")

    plt.tight_layout()
    plt.savefig(save_dir / "original_structure.png")
    plt.close()


def plot_natural_period_and_structure(
    model, ckpt_dir, dataset, dataset_name, norm_dict, index
):

    print(
        f"Visualizing {dataset_name} -- structure_{index} -- natural periods predictions......"
    )
    # Make directory
    save_dir = (
        ckpt_dir / dataset_name / f"structure_{index}"
    )  # /train/structure_0/attention_head_0.png
    save_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    g = dataset[index]
    loader = DataLoader([g], batch_size=1)
    batch = next(iter(loader))
    batch = g.clone().to(device)
    batch.ptr = torch.tensor([0, batch.x.shape[0]]).to(device)
    batch.sampled_index = [batch.sampled_index]
    # batch.masked_index = [batch.masked_index]
    batch.batch = torch.zeros(batch.x.shape[0]).to(device).to(torch.int64)
    model.eval()

    x_denorm = denormalize_x(batch.x[:, :6], norm_dict)
    x_coord = x_denorm[:, 3].cpu().numpy()
    y_coord = x_denorm[:, 4].cpu().numpy()
    z_coord = x_denorm[:, 5].cpu().numpy()

    b_true = batch.edge_attr[:, 2].cpu().numpy()
    d_true = batch.edge_attr[:, 3].cpu().numpy()
    column_max = 150
    column_min = 90
    beam_b_max = 80
    beam_b_min = 55
    beam_d_min = 75
    beam_d_max = 100

    # get the max member length
    ml_max = norm_dict["elem_length"][1]
    beam_edges = [
        z_coord[batch.edge_index[0, edge]] == z_coord[batch.edge_index[1, edge]]
        for edge in range(batch.edge_index.size(1))
    ]
    y_beam_edges = [
        y_coord[batch.edge_index[0, edge]] != y_coord[batch.edge_index[1, edge]]
        for edge in range(batch.edge_index.size(1))
    ]
    x_beam_edges = [
        x_coord[batch.edge_index[0, edge]] != x_coord[batch.edge_index[1, edge]]
        for edge in range(batch.edge_index.size(1))
    ]
    # and the rest are columns

    fig = plt.figure(figsize=(8, 5))

    # plot original structure (left)
    ax1 = fig.add_subplot(
        111,
        projection="3d",
        facecolor="w",
    )
    ax1.set_axis_off()
    # plot nodes
    ax1.scatter(x_coord, y_coord, z_coord, color="black", s=10)

    # column as green
    col_edge_color = [
        (
            (
                (
                    0.9
                    - 0.8
                    * np.sqrt(
                        (
                            b_true[i] * column_max * d_true[i] * column_max
                            - column_min * column_min
                            + 10
                        )
                        / (column_max * column_max - column_min * column_min + 10)
                    )
                ),
                (
                    0.9
                    - 0.8
                    * np.sqrt(
                        (
                            b_true[i] * column_max * d_true[i] * column_max
                            - column_min * column_min
                            + 10
                        )
                        / (column_max * column_max - column_min * column_min + 10)
                    )
                ),
                1,
            )
            if b_true[i] > 0
            else (0.9, 0.9, 1)
        )
        for i in range(len(b_true))
    ]
    # # transfer the list to 2d array
    col_edge_color = np.array(col_edge_color)

    # # beam as blue
    beam_edge_color = [
        (
            (
                1,
                (
                    0.9
                    - 0.8
                    * np.sqrt(
                        (
                            b_true[i] * column_max * d_true[i] * column_max
                            - beam_b_min * beam_d_min
                            + 10
                        )
                        / (beam_b_max * beam_d_max - beam_b_min * beam_d_min + 10)
                    )
                ),
                (
                    0.9
                    - 0.8
                    * np.sqrt(
                        (
                            b_true[i] * column_max * d_true[i] * column_max
                            - beam_b_min * beam_d_min
                            + 10
                        )
                        / (beam_b_max * beam_d_max - beam_b_min * beam_d_min + 10)
                    )
                ),
            )
            if b_true[i] > 0
            else (1, 0.9, 0.9)
        )
        for i in range(len(b_true))
    ]
    beam_edge_color = np.array(beam_edge_color)
    edge_pos = np.array(
        [
            (
                (x_coord[u] + x_coord[v]) / 2,
                (y_coord[u] + y_coord[v]) / 2,
                (z_coord[u] + z_coord[v]) / 2,
                x_coord[v],
                y_coord[v],
                z_coord[v],
            )
            for u, v in batch.edge_index.T
        ]
    )

    # plot beams
    for e, color in zip(edge_pos[beam_edges,], beam_edge_color[beam_edges,]):
        # print(f'beams edge: {e}')
        xx = [e[0], e[3]]
        yy = [e[1], e[4]]
        zz = [e[2], e[5]]

        ax1.plot(xx, yy, zz, c=color, linewidth=3)

    # plot columns
    for e, color in zip(
        edge_pos[~np.array(beam_edges),], col_edge_color[~np.array(beam_edges),]
    ):
        xx = [e[0], e[3]]
        yy = [e[1], e[4]]
        zz = [e[2], e[5]]
        # print(f'columns edge: {e}')
        ax1.plot(xx, yy, zz, c=color, linewidth=3)

    # predict the structure
    noise_rate = 0.0
    with torch.no_grad():

        y = batch.y.clone().detach()

        # extract the natural period for each structure
        y = get_graph_level_target(y, batch.ptr)

        output = model(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr
        )

    y = denormalize_y(y, norm_dict)
    output = denormalize_y(output, norm_dict)

    y = y[:, :3].cpu().numpy()
    output = output[:, :3].cpu().numpy()

    # change the view init
    ax1.view_init(elev=10, azim=30)

    # write the true and predicted natural period on the plot
    # Adding 2D text overlay
    text_ax = fig.add_axes(
        [0.1, 0.1, 0.8, 0.2]
    )  # x, y, width, height in normalized coordinates
    text_ax.axis("off")  # Turn off the axis

    x_span_num = x_denorm[0, 0]
    y_span_num = x_denorm[0, 1]
    floor_num = x_denorm[0, 2]
    # Adding text annotations
    text_lines = [f"{int(floor_num)}F, {int(x_span_num)} x {int(y_span_num)} spans "]

    for i, line in enumerate(text_lines):
        text_ax.text(
            0.1, 0.7, line, transform=text_ax.transAxes, fontsize=18, color="black"
        )

    text_lines = [
        f"True",
        f"1st period (y): {y[0,0]:.2f} s",
        f"2nd period (y): {y[0,1]:.2f} s",
        f"3rd period (y): {y[0,2]:.2f} s",
    ]

    for i, line in enumerate(text_lines):
        fontsize = 15 if i == 0 else 12
        text_ax.text(
            0.1,
            0.5 - i * 0.2,
            line,
            transform=text_ax.transAxes,
            fontsize=fontsize,
            color="black",
        )

    text_lines = [
        f"Predict",
        f"1st period (output): {output[0,0]:.2f} s",
        f"2nd period (output): {output[0,1]:.2f} s",
        f"3rd period (output): {output[0,2]:.2f} s",
    ]

    for i, line in enumerate(text_lines):
        fontsize = 15 if i == 0 else 12
        text_ax.text(
            0.6,
            0.5 - i * 0.2,
            line,
            transform=text_ax.transAxes,
            fontsize=fontsize,
            color="grey",
        )

    # plt.tight_layout()
    plt.savefig(save_dir / f"natural_period.png")
    plt.close()
