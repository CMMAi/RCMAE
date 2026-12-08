import torch
from torch_geometric.loader import DataLoader
from copy import deepcopy
import random


# pretrain and natural period
def get_norm_dict(dataset, norm_dict, Y_or_not=True):
    batch_size = 1
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # define the max value for each feature

    max_grid_num = 0
    max_coord = 0
    max_modal_shape = 0
    max_period = 0
    max_mass = 0
    max_fc = 0
    max_b = 0
    max_d = 0
    max_length = 0
    max_Mn = 0
    max_momB = 0
    max_momD = 0
    max_momE = 0
    max_rotC = 0
    max_rotD = 0

    # go through every batch
    for batch1 in loader:

        graph = batch1

        x, y, edge_attr = graph.x, graph.y, graph.edge_attr

        # X
        max_grid_num_batch = torch.max(torch.abs(x[:, :3])).item()
        if max_grid_num_batch > max_grid_num:
            max_grid_num = max_grid_num_batch

        max_coord_batch = torch.max(torch.abs(x[:, 3:6])).item()
        if max_coord_batch > max_coord:
            max_coord = max_coord_batch

        max_mass_batch = torch.max(torch.abs(x[:, 6:7])).item()
        if max_mass_batch > max_mass:
            max_mass = max_mass_batch

        max_fc_batch = torch.max(torch.abs(x[:, list(range(7, 73, 11))])).item()
        if max_fc_batch > max_fc:
            max_fc = max_fc_batch

        max_b_batch = torch.max(torch.abs(x[:, list(range(8, 73, 11))])).item()
        if max_b_batch > max_b:
            max_b = max_b_batch

        max_d_batch = torch.max(torch.abs(x[:, list(range(9, 73, 11))])).item()
        if max_d_batch > max_d:
            max_d = max_d_batch

        max_length_batch = torch.max(torch.abs(x[:, list(range(10, 73, 11))])).item()
        if max_length_batch > max_length:
            max_length = max_length_batch

        max_Mn_pos_batch = torch.max(torch.abs(x[:, list(range(11, 73, 11))])).item()
        max_Mn_neg_batch = torch.max(torch.abs(x[:, list(range(12, 73, 11))])).item()
        max_Mn_batch = max(max_Mn_pos_batch, max_Mn_neg_batch)
        if max_Mn_batch > max_Mn:
            max_Mn = max_Mn_batch

        max_momB_batch = torch.max(torch.abs(x[:, list(range(13, 73, 11))])).item()
        if max_momB_batch > max_momB:
            max_momB = max_momB_batch

        max_momD_batch = torch.max(torch.abs(x[:, list(range(14, 73, 11))])).item()
        if max_momD_batch > max_momD:
            max_momD = max_momD_batch

        max_momE_batch = torch.max(torch.abs(x[:, list(range(15, 73, 11))])).item()
        if max_momE_batch > max_momE:
            max_momE = max_momE_batch

        max_rotC_batch = torch.max(torch.abs(x[:, list(range(16, 73, 11))])).item()
        if max_rotC_batch > max_rotC:
            max_rotC = max_rotC_batch

        max_rotD_batch = torch.max(torch.abs(x[:, list(range(17, 73, 11))])).item()
        if max_rotD_batch > max_rotD:
            max_rotD = max_rotD_batch

        # Y
        if Y_or_not:
            new_y = deepcopy(y)
            if new_y.dim() == 3:
                new_y = new_y.squeeze(1)
            max_modal_shape_batch = torch.max(torch.abs(new_y[:, 3:12])).item()
            if max_modal_shape_batch > max_modal_shape:
                max_modal_shape = max_modal_shape_batch

            max_period_batch = torch.max(torch.abs(new_y[:, 0:3])).item()
            if max_period_batch > max_period:
                max_period = max_period_batch

    # store min and max value to dictionary
    # x
    min_grid_num = 0
    norm_dict["grid_num"] = [min_grid_num, max_grid_num]

    min_coord = 0
    norm_dict["coord"] = [min_coord, max_coord]

    min_mass = 0
    norm_dict["mass"] = [min_mass, max_mass]

    min_fc = 0
    norm_dict["fc"] = [min_fc, max_fc]

    min_b = 0
    norm_dict["b"] = [min_b, max_b]

    min_d = 0
    norm_dict["d"] = [min_d, max_d]

    min_length = 0
    norm_dict["elem_length"] = [min_length, max_length]

    min_Mn = 0
    norm_dict["Mn"] = [min_Mn, max_Mn]

    min_momB = 0
    norm_dict["momB"] = [min_momB, max_momB]

    min_momD = 0
    norm_dict["momD"] = [min_momD, max_momD]

    min_momE = 0
    norm_dict["momE"] = [min_momE, max_momE]

    min_rotC = 0
    norm_dict["rotC"] = [min_rotC, max_rotC]

    min_rotD = 0
    norm_dict["rotD"] = [min_rotD, max_rotD]

    # y
    if Y_or_not:
        min_modal_shape = 0
        norm_dict["modal_shape"] = [min_modal_shape, max_modal_shape]

        min_period = 0
        norm_dict["period"] = [min_period, max_period]

    return norm_dict


def normalize(original_graph, norm_dict):
    graph = deepcopy(original_graph)

    # X
    graph.x[:, :3] = (graph.x[:, :3] - norm_dict["grid_num"][0]) / (
        norm_dict["grid_num"][1] - norm_dict["grid_num"][0]
    )
    graph.x[:, 3:6] = (graph.x[:, 3:6] - norm_dict["coord"][0]) / (
        norm_dict["coord"][1] - norm_dict["coord"][0]
    )
    graph.x[:, 6:7] = (graph.x[:, 6:7] - norm_dict["mass"][0]) / (
        norm_dict["mass"][1] - norm_dict["mass"][0]
    )
    graph.x[:, list(range(7, 73, 11))] = (
        graph.x[:, list(range(7, 73, 11))] - norm_dict["fc"][0]
    ) / (norm_dict["fc"][1] - norm_dict["fc"][0])
    graph.x[:, list(range(8, 73, 11))] = (
        graph.x[:, list(range(8, 73, 11))] - norm_dict["b"][0]
    ) / (norm_dict["b"][1] - norm_dict["b"][0])
    graph.x[:, list(range(9, 73, 11))] = (
        graph.x[:, list(range(9, 73, 11))] - norm_dict["d"][0]
    ) / (norm_dict["d"][1] - norm_dict["d"][0])
    graph.x[:, list(range(10, 73, 11))] = (
        graph.x[:, list(range(10, 73, 11))] - norm_dict["elem_length"][0]
    ) / (norm_dict["elem_length"][1] - norm_dict["elem_length"][0])
    graph.x[:, list(range(11, 73, 11))] = (
        graph.x[:, list(range(11, 73, 11))] - norm_dict["Mn"][0]
    ) / (norm_dict["Mn"][1] - norm_dict["Mn"][0])
    graph.x[:, list(range(12, 73, 11))] = (
        graph.x[:, list(range(12, 73, 11))] - norm_dict["Mn"][0]
    ) / (norm_dict["Mn"][1] - norm_dict["Mn"][0])
    graph.x[:, list(range(13, 73, 11))] = (
        graph.x[:, list(range(13, 73, 11))] - norm_dict["momB"][0]
    ) / (norm_dict["momB"][1] - norm_dict["momB"][0])
    graph.x[:, list(range(14, 73, 11))] = (
        graph.x[:, list(range(14, 73, 11))] - norm_dict["momD"][0]
    ) / (norm_dict["momD"][1] - norm_dict["momD"][0])
    graph.x[:, list(range(15, 73, 11))] = (
        graph.x[:, list(range(15, 73, 11))] - norm_dict["momE"][0]
    ) / (norm_dict["momE"][1] - norm_dict["momE"][0])
    graph.x[:, list(range(16, 73, 11))] = (
        graph.x[:, list(range(16, 73, 11))] - norm_dict["rotC"][0]
    ) / (norm_dict["rotC"][1] - norm_dict["rotC"][0])
    graph.x[:, list(range(17, 73, 11))] = (
        graph.x[:, list(range(17, 73, 11))] - norm_dict["rotD"][0]
    ) / (norm_dict["rotD"][1] - norm_dict["rotD"][0])

    # Y
    graph.y[:, :3] = (graph.y[:, :3] - norm_dict["period"][0]) / (
        norm_dict["period"][1] - norm_dict["period"][0]
    )
    graph.y[:, 3:12] = (graph.y[:, 3:12] - norm_dict["modal_shape"][0]) / (
        norm_dict["modal_shape"][1] - norm_dict["modal_shape"][0]
    )

    graph.edge_attr[:, 0] = (graph.edge_attr[:, 0] - norm_dict["elem_length"][0]) / (
        norm_dict["elem_length"][1] - norm_dict["elem_length"][0]
    )
    graph.edge_attr[:, 1] = (graph.edge_attr[:, 1] - norm_dict["fc"][0]) / (
        norm_dict["fc"][1] - norm_dict["fc"][0]
    )
    graph.edge_attr[:, 2] = (graph.edge_attr[:, 2] - norm_dict["b"][0]) / (
        norm_dict["b"][1] - norm_dict["b"][0]
    )
    graph.edge_attr[:, 3] = (graph.edge_attr[:, 3] - norm_dict["d"][0]) / (
        norm_dict["d"][1] - norm_dict["d"][0]
    )
    graph.edge_attr[:, 4] = (graph.edge_attr[:, 4] - norm_dict["Mn"][0]) / (
        norm_dict["Mn"][1] - norm_dict["Mn"][0]
    )
    graph.edge_attr[:, 5] = (graph.edge_attr[:, 5] - norm_dict["Mn"][0]) / (
        norm_dict["Mn"][1] - norm_dict["Mn"][0]
    )
    graph.edge_attr[:, 6] = (graph.edge_attr[:, 6] - norm_dict["momB"][0]) / (
        norm_dict["momB"][1] - norm_dict["momB"][0]
    )
    graph.edge_attr[:, 7] = (graph.edge_attr[:, 7] - norm_dict["momD"][0]) / (
        norm_dict["momD"][1] - norm_dict["momD"][0]
    )
    graph.edge_attr[:, 8] = (graph.edge_attr[:, 8] - norm_dict["momE"][0]) / (
        norm_dict["momE"][1] - norm_dict["momE"][0]
    )
    graph.edge_attr[:, 9] = (graph.edge_attr[:, 9] - norm_dict["rotC"][0]) / (
        norm_dict["rotC"][1] - norm_dict["rotC"][0]
    )
    graph.edge_attr[:, 10] = (graph.edge_attr[:, 10] - norm_dict["rotD"][0]) / (
        norm_dict["rotD"][1] - norm_dict["rotD"][0]
    )

    assert graph.x.shape[1] == 73
    assert graph.y.shape[1] == 12

    return graph


def structureSampling(normed_graph, norm_dict, random_sample):
    graph = deepcopy(normed_graph)

    # if random sample
    if random_sample:
        node_num = graph.x.shape[0]
        sampled_rate = 0.1
        sampled_num = int(node_num * sampled_rate)
        indexes = list(range(node_num))
        random.shuffle(indexes)
        sampled_indexes = indexes[:sampled_num]
        sampled_indexes.sort()
        graph.sampled_index = tuple(sampled_indexes)
        return graph

    # if not random sample
    # Sampled the node on the zigzag path in each story.
    x_grid_num, y_grid_num, z_grid_num = graph.grid_num.numpy().astype(int)
    x_grid_num, y_grid_num = x_grid_num - 1, y_grid_num - 1
    sampled_xy_coord = []
    if_x_more = True if x_grid_num >= y_grid_num else False
    x = 0
    y = 0
    increase = False
    while (x <= x_grid_num) if if_x_more else (y <= y_grid_num):
        sampled_xy_coord.append([x, y])

        # Check if need to change direction of zigzag.
        if (if_x_more and (y == 0 or y == y_grid_num)) or (
            not if_x_more and (x == 0 or x == x_grid_num)
        ):
            increase = not increase

        # Update the zigzag pointer
        if increase:
            x += 1
            y += 1
        else:
            if if_x_more:
                x += 1
                y -= 1
            else:
                x -= 1
                y += 1

    sampled_node_index = []
    topology = denormalize_x(graph.x[:, :6], norm_dict)
    for index in range(graph.x.shape[0]):
        # Check if node's x, z grid coord is in the zigzag path.
        x_grid, y_grid, z_grid = topology[index, 3:6].cpu().numpy()
        if [x_grid, y_grid] in sampled_xy_coord:
            sampled_node_index.append(index)

    # Reduce the number of sampled node for more data number.
    sampled_node_index = [
        index for i, index in enumerate(sampled_node_index) if i % 2 == 0
    ]
    graph.sampled_index = tuple(sampled_node_index)

    return graph


def no_sample_only_mask(normed_graph, norm_dict, mask_rate=0.1):

    graph = deepcopy(normed_graph)

    # Not Sampling nodes
    x_grid_num, y_grid_num, z_grid_num = graph.grid_num.numpy().astype(int)
    x_grid_num, y_grid_num = x_grid_num - 1, y_grid_num - 1

    sampled_node_index = []
    topology = denormalize_x(graph.x[:, :6], norm_dict)
    for index in range(graph.x.shape[0]):
        sampled_node_index.append(index)

    graph.sampled_index = tuple(sampled_node_index)

    # Masking nodes
    # random pick node to mask
    num_of_choices = int(graph.x.shape[0] * mask_rate)
    node_list = [i for i in range(graph.x.shape[0])]
    masked_node_index = random.sample(node_list, num_of_choices)

    graph.masked_index = tuple(masked_node_index)

    return graph


def no_sample_no_mask(normed_graph, norm_dict):
    graph = deepcopy(normed_graph)

    # Not Sampling nodes
    x_grid_num, y_grid_num, z_grid_num = graph.grid_num.numpy().astype(int)
    x_grid_num, y_grid_num = x_grid_num - 1, y_grid_num - 1

    sampled_node_index = []
    for index in range(graph.x.shape[0]):
        sampled_node_index.append(index)

    graph.sampled_index = tuple(sampled_node_index)

    return graph


# Normalize the whole dataset.
def normalize_dataset(dataset, random_sample=False, mask_rate=0.1):
    norm_dict = dict()
    norm_dict = get_norm_dict(dataset, norm_dict)
    normed_dataset = []

    for graph in dataset:
        graph_norm = normalize(graph, norm_dict)
        graph_norm = no_sample_only_mask(graph_norm, norm_dict, mask_rate=mask_rate)
        normed_dataset.append(graph_norm)

    return normed_dataset, norm_dict


# Normalize the whole dataset.
def normalize_dataset_wo_mask(dataset, random_sample=False):
    norm_dict = dict()
    norm_dict = get_norm_dict(dataset, norm_dict)
    normed_dataset = []

    for graph in dataset:
        graph_norm = normalize(graph, norm_dict)
        graph_norm = no_sample_no_mask(graph_norm, norm_dict)
        normed_dataset.append(graph_norm)

    return normed_dataset, norm_dict


def normalize_graphs_in_place(graphs):
    """Same result as normalize_dataset_wo_mask(graphs), but each raw graph in the list is replaced by its
    normalised copy as soon as it is made, so the raw and the normalised dataset are never both in memory."""
    norm_dict = get_norm_dict(graphs, dict())
    for i in range(len(graphs)):
        graphs[i] = no_sample_no_mask(normalize(graphs[i], norm_dict), norm_dict)
    return graphs, norm_dict


def normalize_with_normDict(norm_dict, dataset, random_sample=False, mask_rate=0.1):
    for key in norm_dict.keys():
        max_value = norm_dict[key]
        norm_dict[key] = [0, max_value]

    new_dataset = []

    for graph_original in dataset:
        graph_norm = normalize(graph_original, norm_dict)
        graph_norm = no_sample_no_mask(graph_norm, norm_dict)
        new_dataset.append(graph_norm)

    return new_dataset, norm_dict


def normalize_with_fullnormDict(norm_dict, dataset):
    new_dataset = []

    for graph_original in dataset:
        graph_norm = normalize(graph_original, norm_dict)
        graph_norm = no_sample_no_mask(graph_norm, norm_dict)
        new_dataset.append(graph_norm)

    return new_dataset, norm_dict


# denormalize
def denormalize(norm_graph, norm_dict):
    graph = deepcopy(norm_graph)

    graph[:, :3] = (
        graph[:, :3] * (norm_dict["grid_num"][1] - norm_dict["grid_num"][0])
        + norm_dict["grid_num"][0]
    )
    graph[:, 3:6] = (
        graph[:, 3:6] * (norm_dict["coord"][1] - norm_dict["coord"][0])
        + norm_dict["coord"][0]
    )
    graph[:, 6:7] = (
        graph[:, 6:7] * (norm_dict["mass"][1] - norm_dict["mass"][0])
        + norm_dict["mass"][0]
    )

    graph[:, list(range(7, 73, 11))] = (
        graph[:, list(range(7, 73, 11))] * (norm_dict["fc"][1] - norm_dict["fc"][0])
        + norm_dict["fc"][0]
    )
    graph[:, list(range(8, 73, 11))] = (
        graph[:, list(range(8, 73, 11))] * (norm_dict["b"][1] - norm_dict["b"][0])
        + norm_dict["b"][0]
    )
    graph[:, list(range(9, 73, 11))] = (
        graph[:, list(range(9, 73, 11))] * (norm_dict["d"][1] - norm_dict["d"][0])
        + norm_dict["d"][0]
    )
    graph[:, list(range(10, 73, 11))] = (
        graph[:, list(range(10, 73, 11))]
        * (norm_dict["elem_length"][1] - norm_dict["elem_length"][0])
        + norm_dict["elem_length"][0]
    )
    graph[:, list(range(11, 73, 11))] = (
        graph[:, list(range(11, 73, 11))] * (norm_dict["Mn"][1] - norm_dict["Mn"][0])
        + norm_dict["Mn"][0]
    )
    graph[:, list(range(12, 73, 11))] = (
        graph[:, list(range(12, 73, 11))] * (norm_dict["Mn"][1] - norm_dict["Mn"][0])
        + norm_dict["Mn"][0]
    )
    graph[:, list(range(13, 73, 11))] = (
        graph[:, list(range(13, 73, 11))]
        * (norm_dict["momB"][1] - norm_dict["momB"][0])
        + norm_dict["momB"][0]
    )
    graph[:, list(range(14, 73, 11))] = (
        graph[:, list(range(14, 73, 11))]
        * (norm_dict["momD"][1] - norm_dict["momD"][0])
        + norm_dict["momD"][0]
    )
    graph[:, list(range(15, 73, 11))] = (
        graph[:, list(range(15, 73, 11))]
        * (norm_dict["momE"][1] - norm_dict["momE"][0])
        + norm_dict["momE"][0]
    )
    graph[:, list(range(16, 73, 11))] = (
        graph[:, list(range(16, 73, 11))]
        * (norm_dict["rotC"][1] - norm_dict["rotC"][0])
        + norm_dict["rotC"][0]
    )
    graph[:, list(range(17, 73, 11))] = (
        graph[:, list(range(17, 73, 11))]
        * (norm_dict["rotD"][1] - norm_dict["rotD"][0])
        + norm_dict["rotD"][0]
    )

    return graph


def denormalize_x(norm_x, norm_dict):
    x = deepcopy(norm_x)
    x[:, :3] = (
        x[:, :3] * (norm_dict["grid_num"][1] - norm_dict["grid_num"][0])
        + norm_dict["grid_num"][0]
    )
    x[:, 3:6] = (
        x[:, 3:6] * (norm_dict["coord"][1] - norm_dict["coord"][0])
        + norm_dict["coord"][0]
    )
    return x


def denormalize_y(norm_y, norm_dict):
    y = deepcopy(norm_y)
    y[:, :3] = (
        y[:, :3] * (norm_dict["period"][1] - norm_dict["period"][0])
        + norm_dict["period"][0]
    )
    y[:, 3:12] = (
        y[:, 3:12] * (norm_dict["modal_shape"][1] - norm_dict["modal_shape"][0])
        + norm_dict["modal_shape"][0]
    )
    return y


# Static
def get_norm_dict_Static(dataset, norm_dict, x_norm_dict, ph_or_not=False):
    batch_size = 1
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # define the max value for each feature
    max_disp = 0
    max_moment = 0
    max_shear = 0
    max_load = 0

    for batch1 in loader:
        graph = batch1

        load, x, y, edge_attr = graph.load, graph.x, graph.y, graph.edge_attr

        # Y
        if ph_or_not:
            pass
        else:
            max_disp_batch = torch.max(torch.abs(y[:, 0:2])).item()
            if max_disp_batch > max_disp:
                max_disp = max_disp_batch

            max_moment_batch = torch.max(torch.abs(y[:, 2:14])).item()
            if max_moment_batch > max_moment:
                max_moment = max_moment_batch

            max_shear_batch = torch.max(torch.abs(y[:, 14:26])).item()
            if max_shear_batch > max_shear:
                max_shear = max_shear_batch

        # Load
        max_load_batch = torch.max(torch.abs(load[:, :])).item()
        if max_load_batch > max_load:
            max_load = max_load_batch

    # store min and max value to dictionary
    # x
    norm_dict["grid_num"] = x_norm_dict["grid_num"]

    norm_dict["coord"] = x_norm_dict["coord"]

    norm_dict["mass"] = x_norm_dict["mass"]

    norm_dict["fc"] = x_norm_dict["fc"]

    norm_dict["b"] = x_norm_dict["b"]

    norm_dict["d"] = x_norm_dict["d"]

    norm_dict["elem_length"] = x_norm_dict["elem_length"]

    norm_dict["Mn"] = x_norm_dict["Mn"]

    norm_dict["momB"] = x_norm_dict["momB"]

    norm_dict["momD"] = x_norm_dict["momD"]

    norm_dict["momE"] = x_norm_dict["momE"]

    norm_dict["rotC"] = x_norm_dict["rotC"]

    norm_dict["rotD"] = x_norm_dict["rotD"]

    # y
    if ph_or_not:
        pass
    else:
        min_disp = 0
        norm_dict["disp"] = [min_disp, max_disp]

        # Here normalize response momentY with each section's My_z (yielding moment)
        min_moment = 0
        norm_dict["moment"] = [min_moment, max_moment]

        min_shear = 0
        norm_dict["shear"] = [min_shear, max_shear]

    min_load = 0
    norm_dict["load"] = [min_load, max_load]

    return norm_dict


def normalize_Static(original_graph, norm_dict, ph_or_not=False):
    graph = deepcopy(original_graph)

    # X
    graph.x[:, :3] = (graph.x[:, :3] - norm_dict["grid_num"][0]) / (
        norm_dict["grid_num"][1] - norm_dict["grid_num"][0]
    )
    graph.x[:, 3:6] = (graph.x[:, 3:6] - norm_dict["coord"][0]) / (
        norm_dict["coord"][1] - norm_dict["coord"][0]
    )
    graph.x[:, 6:7] = (graph.x[:, 6:7] - norm_dict["mass"][0]) / (
        norm_dict["mass"][1] - norm_dict["mass"][0]
    )
    graph.x[:, list(range(7, 73, 11))] = (
        graph.x[:, list(range(7, 73, 11))] - norm_dict["fc"][0]
    ) / (norm_dict["fc"][1] - norm_dict["fc"][0])
    graph.x[:, list(range(8, 73, 11))] = (
        graph.x[:, list(range(8, 73, 11))] - norm_dict["b"][0]
    ) / (norm_dict["b"][1] - norm_dict["b"][0])
    graph.x[:, list(range(9, 73, 11))] = (
        graph.x[:, list(range(9, 73, 11))] - norm_dict["d"][0]
    ) / (norm_dict["d"][1] - norm_dict["d"][0])
    graph.x[:, list(range(10, 73, 11))] = (
        graph.x[:, list(range(10, 73, 11))] - norm_dict["elem_length"][0]
    ) / (norm_dict["elem_length"][1] - norm_dict["elem_length"][0])
    graph.x[:, list(range(11, 73, 11))] = (
        graph.x[:, list(range(11, 73, 11))] - norm_dict["Mn"][0]
    ) / (norm_dict["Mn"][1] - norm_dict["Mn"][0])
    graph.x[:, list(range(12, 73, 11))] = (
        graph.x[:, list(range(12, 73, 11))] - norm_dict["Mn"][0]
    ) / (norm_dict["Mn"][1] - norm_dict["Mn"][0])
    graph.x[:, list(range(13, 73, 11))] = (
        graph.x[:, list(range(13, 73, 11))] - norm_dict["momB"][0]
    ) / (norm_dict["momB"][1] - norm_dict["momB"][0])
    graph.x[:, list(range(14, 73, 11))] = (
        graph.x[:, list(range(14, 73, 11))] - norm_dict["momD"][0]
    ) / (norm_dict["momD"][1] - norm_dict["momD"][0])
    graph.x[:, list(range(15, 73, 11))] = (
        graph.x[:, list(range(15, 73, 11))] - norm_dict["momE"][0]
    ) / (norm_dict["momE"][1] - norm_dict["momE"][0])
    graph.x[:, list(range(16, 73, 11))] = (
        graph.x[:, list(range(16, 73, 11))] - norm_dict["rotC"][0]
    ) / (norm_dict["rotC"][1] - norm_dict["rotC"][0])
    graph.x[:, list(range(17, 73, 11))] = (
        graph.x[:, list(range(17, 73, 11))] - norm_dict["rotD"][0]
    ) / (norm_dict["rotD"][1] - norm_dict["rotD"][0])

    # Y
    if ph_or_not:
        pass
    else:
        graph.y[:, 0:2] = (graph.y[:, 0:2] - norm_dict["disp"][0]) / (
            norm_dict["disp"][1] - norm_dict["disp"][0]
        )
        graph.y[:, 2:14] = (graph.y[:, 2:14] - norm_dict["moment"][0]) / (
            norm_dict["moment"][1] - norm_dict["moment"][0]
        )
        graph.y[:, 14:26] = (graph.y[:, 14:26] - norm_dict["shear"][0]) / (
            norm_dict["shear"][1] - norm_dict["shear"][0]
        )

    # edge_attr
    graph.edge_attr[:, 0] = (graph.edge_attr[:, 0] - norm_dict["elem_length"][0]) / (
        norm_dict["elem_length"][1] - norm_dict["elem_length"][0]
    )
    graph.edge_attr[:, 1] = (graph.edge_attr[:, 1] - norm_dict["fc"][0]) / (
        norm_dict["fc"][1] - norm_dict["fc"][0]
    )
    graph.edge_attr[:, 2] = (graph.edge_attr[:, 2] - norm_dict["b"][0]) / (
        norm_dict["b"][1] - norm_dict["b"][0]
    )
    graph.edge_attr[:, 3] = (graph.edge_attr[:, 3] - norm_dict["d"][0]) / (
        norm_dict["d"][1] - norm_dict["d"][0]
    )
    graph.edge_attr[:, 4] = (graph.edge_attr[:, 4] - norm_dict["Mn"][0]) / (
        norm_dict["Mn"][1] - norm_dict["Mn"][0]
    )
    graph.edge_attr[:, 5] = (graph.edge_attr[:, 5] - norm_dict["Mn"][0]) / (
        norm_dict["Mn"][1] - norm_dict["Mn"][0]
    )
    graph.edge_attr[:, 6] = (graph.edge_attr[:, 6] - norm_dict["momB"][0]) / (
        norm_dict["momB"][1] - norm_dict["momB"][0]
    )
    graph.edge_attr[:, 7] = (graph.edge_attr[:, 7] - norm_dict["momD"][0]) / (
        norm_dict["momD"][1] - norm_dict["momD"][0]
    )
    graph.edge_attr[:, 8] = (graph.edge_attr[:, 8] - norm_dict["momE"][0]) / (
        norm_dict["momE"][1] - norm_dict["momE"][0]
    )
    graph.edge_attr[:, 9] = (graph.edge_attr[:, 9] - norm_dict["rotC"][0]) / (
        norm_dict["rotC"][1] - norm_dict["rotC"][0]
    )
    graph.edge_attr[:, 10] = (graph.edge_attr[:, 10] - norm_dict["rotD"][0]) / (
        norm_dict["rotD"][1] - norm_dict["rotD"][0]
    )

    # Load
    graph.load[:, 0:2] = (graph.load - norm_dict["load"][0]) / (
        norm_dict["load"][1] - norm_dict["load"][0]
    )

    graph.edge_attr = graph.edge_attr[:, :11]
    assert graph.x.shape[1] == 73

    return graph


def normalize_dataset_Static(dataset, random_sample=False, ph_or_not=False):
    x_norm_dict = dict()
    x_norm_dict = get_norm_dict(dataset, x_norm_dict, False)
    norm_dict = dict()
    norm_dict = get_norm_dict_Static(dataset, norm_dict, x_norm_dict, ph_or_not)
    normed_dataset = []

    for graph in dataset:
        graph_norm = normalize_Static(graph, norm_dict, ph_or_not)
        graph_norm = structureSampling(graph_norm, norm_dict, random_sample)
        normed_dataset.append(graph_norm)

    return normed_dataset, norm_dict


def normalize_with_normDict_Static(
    x_norm_dict, dataset, random_sample=False, ph_or_not=False
):
    for key in x_norm_dict.keys():
        max_value = x_norm_dict[key]
        x_norm_dict[key] = [0, max_value]

    norm_dict = dict()
    norm_dict = get_norm_dict_Static(dataset, norm_dict, x_norm_dict, ph_or_not)

    new_dataset = []
    sampled_dataset = []

    for graph_original in dataset:

        graph_norm = normalize_Static(graph_original, norm_dict, ph_or_not)
        new_dataset.append(graph_norm)
        graph_sample = structureSampling(graph_norm, norm_dict, random_sample)
        sampled_dataset.append(graph_sample)

    return new_dataset, sampled_dataset, norm_dict


def normalize_with_fullnormDict_Static(
    norm_dict, dataset, random_sample=False, ph_or_not=False
):
    new_dataset = []
    sampled_dataset = []

    for graph_original in dataset:

        graph_norm = normalize_Static(graph_original, norm_dict, ph_or_not)
        new_dataset.append(graph_norm)
        graph_sample = structureSampling(graph_norm, norm_dict, random_sample)
        sampled_dataset.append(graph_sample)

    return new_dataset, sampled_dataset, norm_dict


# Denormalize
def denormalize_Static_y(y, norm_dict):
    norm_y = deepcopy(y)
    norm_y[:, 0:2] = (
        norm_y[:, 0:2] * (norm_dict["disp"][1] - norm_dict["disp"][0])
        + norm_dict["disp"][0]
    )
    norm_y[:, 2:14] = (
        norm_y[:, 2:14] * (norm_dict["moment"][1] - norm_dict["moment"][0])
        + norm_dict["moment"][0]
    )
    norm_y[:, 14:26] = (
        norm_y[:, 14:26] * (norm_dict["shear"][1] - norm_dict["shear"][0])
        + norm_dict["shear"][0]
    )
    return norm_y
