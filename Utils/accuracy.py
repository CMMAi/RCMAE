import torch


def R2_score(node_out, node_y):
    y_bar = torch.sum(torch.mean(node_y))
    SS_tot = torch.sum((node_y - y_bar) ** 2)
    SS_res = torch.sum((node_y - node_out) ** 2)
    R2 = 1 - SS_res / SS_tot
    return R2


def peak_R2_score(node_out, node_y):
    out = torch.max(node_out.abs(), dim=1)[0]
    y = torch.max(node_y.abs(), dim=1)[0]
    mask = y != 0  # mask for zero-value response
    return R2_score(out[mask], y[mask])


def R2_score_wo_Ax_0(node_out, node_y, target):

    R2 = R2_score(node_out, node_y)

    if "Ax" in target:
        mask = node_y[:, :, 18:24] != 0
        Ax_out = node_out[:, :, 18:24][mask]
        Ax_y = node_y[:, :, 18:24][mask]

        out = torch.cat((node_out[:, :, :18].flatten(), Ax_out.flatten()), dim=0)
        out = torch.cat((out, node_out[:, :, 24:].flatten()), dim=0)
        y = torch.cat((node_y[:, :, :18].flatten(), Ax_y.flatten()), dim=0)
        y = torch.cat((y, node_y[:, :, 24:].flatten()), dim=0)

        R2 = R2_score(out, y)

    return R2


def R2_score_wo_0(node_out, node_y, target, time_patch, timesteps, ptr, indices):

    bs = len(ptr) - 1
    for b in range(bs):
        index = indices[b]
        for i in range(node_out.shape[2]):
            if "Ax" in target:
                if i >= 18 and i < 22:
                    for j in range(ptr[b], ptr[b + 1]):
                        mask = node_y[j, : min(index // time_patch, timesteps), i] != 0
                        if (
                            len(
                                node_out[j, : min(index // time_patch, timesteps), i][
                                    mask
                                ]
                            )
                            == 0
                        ):
                            continue
                        else:
                            out = torch.cat(
                                (
                                    out,
                                    node_out[
                                        j, : min(index // time_patch, timesteps), i
                                    ].flatten(),
                                ),
                                dim=0,
                            )
                            y = torch.cat(
                                (
                                    y,
                                    node_y[
                                        j, : min(index // time_patch, timesteps), i
                                    ].flatten(),
                                ),
                                dim=0,
                            )
                else:
                    if i == 0:
                        out = node_out[
                            ptr[b] : ptr[b + 1],
                            : min(index // time_patch, timesteps),
                            i,
                        ].flatten()
                        y = node_y[
                            ptr[b] : ptr[b + 1],
                            : min(index // time_patch, timesteps),
                            i,
                        ].flatten()

                    else:
                        out = torch.cat(
                            (
                                out,
                                node_out[
                                    ptr[b] : ptr[b + 1],
                                    : min(index // time_patch, timesteps),
                                    i,
                                ].flatten(),
                            ),
                            dim=0,
                        )
                        y = torch.cat(
                            (
                                y,
                                node_y[
                                    ptr[b] : ptr[b + 1],
                                    : min(index // time_patch, timesteps),
                                    i,
                                ].flatten(),
                            ),
                            dim=0,
                        )

            else:
                if i == 0:
                    out = node_out[
                        ptr[b] : ptr[b + 1], : min(index // time_patch, timesteps), i
                    ].flatten()
                    y = node_y[
                        ptr[b] : ptr[b + 1], : min(index // time_patch, timesteps), i
                    ].flatten()

                else:
                    out = torch.cat(
                        (
                            out,
                            node_out[
                                ptr[b] : ptr[b + 1],
                                : min(index // time_patch, timesteps),
                                i,
                            ].flatten(),
                        ),
                        dim=0,
                    )
                    y = torch.cat(
                        (
                            y,
                            node_y[
                                ptr[b] : ptr[b + 1],
                                : min(index // time_patch, timesteps),
                                i,
                            ].flatten(),
                        ),
                        dim=0,
                    )

    R2 = R2_score(out, y)

    return R2


def R2_score_wo_0_MAX(node_out, node_y):
    mask = node_y >= 1e-2
    out = node_out[mask]
    y = node_y[mask]

    return R2_score(out, y)


def normalized_MSE(node_out, node_y):
    N = torch.numel(node_y)
    max_val = torch.max(torch.abs(node_y))
    node_out, node_y = node_out / max_val, node_y / max_val
    error = (1 / N) * torch.sum((node_out - node_y) ** 2)
    return error
