import torch
from torch_geometric.data import Data
from .normalization import *
from .accuracy import *
import numpy as np
import sys

sys.path.append("../")
from Models.losses import *


def get_target_index(target):
    target_dict = {}
    y_start, y_finish = -1, -1
    if "acc" in target:
        y_start = 0
        y_finish = 2
        target_dict["acc"] = [0, 2]
    if "vel" in target:
        y_finish = 4
        target_dict["vel"] = [2, 4]
    if "disp" in target:
        y_finish = 6
        target_dict["disp"] = [4, 6]
    if "My" in target:
        y_finish = 12
        target_dict["My"] = [6, 12]
    if "Mz" in target:
        y_finish = 18
        target_dict["Mz"] = [12, 18]
    if "Ax" in target:
        y_finish = 24
        target_dict["Ax"] = [18, 24]
    if "Sy" in target:
        y_finish = 30
        target_dict["Sy"] = [24, 30]
    if "Sz" in target:
        y_finish = 36
        target_dict["Sz"] = [30, 36]

    return y_start, y_finish, target_dict


def get_target_index_static(target):
    target_dict = {}
    y_start, y_finish = -1, -1
    if "disp" in target:
        y_start = 0
        y_finish = 2
        target_dict["disp"] = [0, 2]
    if "My" in target:
        y_finish = 8
        target_dict["My"] = [2, 8]
    if "Mz" in target:
        y_finish = 14
        target_dict["Mz"] = [8, 14]
    if "Sy" in target:
        y_finish = 20
        target_dict["Sy"] = [14, 20]
    if "Sz" in target:
        y_finish = 26
        target_dict["Sz"] = [20, 26]

    return y_start, y_finish, target_dict


# prepare a dictionary to record target accuracy
def get_target_accuracy(args, target_dict):
    target_accuracy_record = dict()
    for target in target_dict.keys():
        target_accuracy_record[target] = np.zeros((3, args.epoch_num))
    return target_accuracy_record


def accumulate_target_accuracy(
    y_start, target_accuracy_record, target_dict, epoch, accuracy, pred, y, t_v=0
):
    for target in target_dict.keys():
        i, j = target_dict[target][0] - y_start, target_dict[target][1] - y_start
        acc = accuracy(pred[:, :, i:j], y[:, :, i:j])
        target_accuracy_record[target][t_v][epoch] += acc
    return target_accuracy_record


def accumulate_target_accuracy_2D(
    y_start, target_accuracy_record, target_dict, epoch, accuracy, pred, y, t_v=0
):
    for target in target_dict.keys():
        i, j = target_dict[target][0] - y_start, target_dict[target][1] - y_start
        acc = accuracy(pred[:, i:j], y[:, i:j])
        target_accuracy_record[target][t_v][epoch] += acc
    return target_accuracy_record


def accumulate_target_accuracy_wo_Ax_0(
    y_start, target_accuracy_record, target_dict, epoch, accuracy, pred, y, t_v=0
):
    for target in target_dict.keys():
        i, j = target_dict[target][0] - y_start, target_dict[target][1] - y_start

        if accuracy.__name__ == "R2_score" and target == "Ax":
            mask = y[:, :, i:j] != 0
            acc = accuracy(pred[:, :, i:j][mask], y[:, :, i:j][mask])

        else:
            acc = accuracy(pred[:, :, i:j], y[:, :, i:j])

        target_accuracy_record[target][t_v][epoch] += acc
    return target_accuracy_record


def average_target_accuracy(target_accuracy_record, epoch, elem_num, t_v=0):
    for target in target_accuracy_record.keys():
        target_accuracy_record[target][t_v][epoch] /= elem_num
    return target_accuracy_record


# prepare a dictionary to record each feature MSE
def get_metrics_record(epoch_num, node_dim):
    metrics_record = dict()
    for i in range(node_dim):
        metrics_record[i] = np.zeros((3, epoch_num))
    return metrics_record


def each_feature_MSE(node_out, node_y):

    num_features = node_out.shape[1]
    MSEs = torch.zeros(num_features)
    for i in range(num_features):

        MSEs[i] = normalized_MSE(node_out[:, i], node_y[:, i])

    return MSEs


def record_each_feature_MSE(metrics_record, epoch, pred, y, t_v=0):
    MSEs = each_feature_MSE(pred, y)
    for i in range(MSEs.shape[0]):
        metrics_record[i][t_v][epoch] += MSEs[i]
    return metrics_record


def average_each_feature_MSE(metrics_record, epoch, elem_num, t_v=0):
    for i in range(len(metrics_record)):
        metrics_record[i][t_v][epoch] /= elem_num
    return metrics_record


# return loss function object list and a empty array to record those loss
def get_metrics(args):
    metrics = []
    metrics_record = np.zeros((3, 3, args.epoch_num))
    for metric in ["MAE", "MSE", "RMSE", "MAPE"]:
        if metric == args.loss_function:
            continue
        metrics.append(
            globals()[metric](**{"accuracy_threshold": args.accuracy_threshold})
        )
    return metrics, metrics_record


def retrieve_masked_y(y, masked_index, ptr, position_dim):

    # create a new y to store the masked y
    new_y = torch.tensor([]).to(y.device)

    for i in range(len(ptr) - 1):
        for index in masked_index[i]:
            # concatenate the masked y
            masked_y = y[ptr[i] + index, position_dim:].unsqueeze(0)
            new_y = torch.cat((new_y, masked_y), 0)

    return new_y


def bool_mask_to_indexes(mask, ptr):
    """bool[N] mask -> per-graph lists of local node indices (the legacy representation)."""
    out = []
    for i in range(len(ptr) - 1):
        start, end = int(ptr[i]), int(ptr[i + 1])
        out.append((mask[start:end].nonzero().flatten()).tolist())
    return out


def select_reconstruction(y, output, mask, ptr, position_dim):
    """Rows the loss should reconstruct, for either mask representation.

    mask: bool[N] (masking="fixed") or per-graph lists of local indices (masking="legacy").
    Returns (output_rows, target_rows) restricted to columns position_dim:, or None when no node
    is selected (the caller should then skip backward/optimizer step for this batch).
    """
    if isinstance(mask, torch.Tensor) and mask.dtype == torch.bool:
        if not bool(mask.any()):
            return None
        return output[mask, position_dim:], y[mask, position_dim:]
    target = retrieve_masked_y(y, mask, ptr, position_dim)
    if target.numel() == 0:
        return None
    return retrieve_masked_y(output, mask, ptr, position_dim), target


def get_graph_level_target(y, ptr):
    graph_level_target = torch.tensor([]).to(y.device)

    for i in range(len(ptr) - 1):
        # get the masked y for each graph
        y_graph = y[ptr[i], :]
        graph_level_target = torch.cat((graph_level_target, y_graph.unsqueeze(0)), 0)

    return graph_level_target
