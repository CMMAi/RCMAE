# Self-defined loss class
# https://spandan-madan.github.io/A-Collection-of-important-tasks-in-pytorch/
import torch
import torch.nn as nn
import torch.nn.functional as F


class SCE(nn.Module):
    def __init__(self):
        super(SCE, self).__init__()
        self.name = "SCE"

    def sce_loss(self, x, y, alpha=4):
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)

        # loss =  - (x * y).sum(dim=-1)
        # loss = (x_h - y_h).norm(dim=1).pow(alpha)

        loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)

        loss = loss.mean()
        return loss

    def forward(self, node_out, node_x, alpha=4):
        sce = self.sce_loss(node_out, node_x, alpha)
        return sce


class SIG(nn.Module):
    def __init__(self):
        super(SIG, self).__init__()
        self.name = "SIG"

    def sig_loss(x, y):
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)

        loss = (x * y).sum(1)
        loss = torch.sigmoid(-loss)
        loss = loss.mean()
        return loss


class MAE(nn.Module):
    def __init__(self):
        super(MAE, self).__init__()
        self.name = "MAE"

    def forward(self, node_out, node_y):
        mae = torch.sum(torch.mean(torch.abs(node_out - node_y), dim=(0, 1)))
        return mae


class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()
        self.name = "MSE"

    def forward(self, node_out, node_y):
        mse = torch.sum(torch.mean((node_out - node_y) ** 2, dim=(0, 1)))
        return mse


class MSE_NRHA_MAX(nn.Module):
    def __init__(self):
        super(MSE_NRHA_MAX, self).__init__()
        self.name = "MSE_NRHA_MAX"

    def forward(self, node_out, node_y):
        mask = node_y >= 1e-2
        # mask = (node_y != 0)
        out = node_out[mask]
        y = node_y[mask]
        mse = torch.sum(torch.mean((out - y) ** 2))
        return mse


class RMSE(nn.Module):
    def __init__(self):
        super(RMSE, self).__init__()
        self.name = "RMSE"

    def forward(self, node_out, node_y):
        mse = torch.sum(torch.mean((node_out - node_y) ** 2, dim=(0, 1)))
        rmse = torch.sqrt(mse)
        return rmse


class MAPE(nn.Module):
    def __init__(self, accuracy_threshold):
        super(MAPE, self).__init__()
        self.name = "MAPE"
        self.accuracy_threshold = accuracy_threshold

    def forward(self, node_out, node_y):
        condition = torch.abs(node_y) > self.accuracy_threshold
        node_out = node_out[condition]
        node_y = node_y[condition]
        mape = torch.mean(torch.abs((node_out - node_y) / node_y))
        return mape


class BCE(nn.Module):
    def __init__(self):
        super(BCE, self).__init__()
        self.name = "BCE"

    def forward(self, node_out, node_y, M_values=None):
        """
        Args:
            node_out: raw logits (before sigmoid) of shape [N, D, ...]
            node_y: target labels in {0,1}, of the same shape as node_out.
        Returns:
            A scalar loss value (BCE).
        """

        # 1) Use PyTorch's BCE with logits in 'none' mode so we can manually reduce:
        #    This gives a per-element loss of shape == node_out.shape.
        bce_per_element = F.binary_cross_entropy_with_logits(
            node_out, node_y.float(), reduction="none"
        )  # shape [N, D, ...]

        # 2) Mask out the "don't care" values (where M_values == 0)
        if M_values is not None:
            mask = M_values != 0
            bce_per_element = bce_per_element[mask]
        bce = torch.mean(bce_per_element)

        return bce


class CE(nn.Module):
    def __init__(self):
        super(CE, self).__init__()
        self.name = "CE"

    def forward(self, node_out, node_y):
        """
        Args:
            node_out: raw logits (before softmax), shape [N, C] (C = num_classes)
            node_y: class indices (not one-hot), shape [N]

        Returns:
            A scalar loss value (cross-entropy loss).
        """
        return F.cross_entropy(node_out, node_y)  # Standard PyTorch CE loss
