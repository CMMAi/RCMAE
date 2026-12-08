import torch
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
import torch.optim as optim
import numpy as np
import time
import random
from datetime import datetime
import os
import json
import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from copy import deepcopy
import sys

sys.path.append("../")
os.environ["OMP_NUM_THREADS"] = "1"

from Models.model import *
from Models.losses import *
from Utils import plot
from Utils import visualize
from Utils import dataset
from Utils import normalization
from Utils import rebar_features
from Utils import utils
from Utils import feature_layout
from Utils import holdout
from Utils.training import make_run_dir, str2bool


def parse_args() -> Namespace:
    parser = ArgumentParser()

    # comment
    parser.add_argument("--comment", type=str, default=" GraphAutoEncoder test ")

    # checkpoint
    parser.add_argument("--ckpt_dir", type=Path, default="./Results/")

    # dataset
    parser.add_argument("--data_root", type=str, default="./Data/",
                        help="folder that contains dataset_name and other_datasets")
    parser.add_argument("--dataset_name", type=str, default="full")
    # bug E: type=list split a single command-line string into characters
    parser.add_argument("--other_datasets", nargs="*", default=[])
    parser.add_argument("--whatAsNode", type=str, default="NodeAsNode")
    parser.add_argument("--data_num", type=int, default=200)
    parser.add_argument("--random_sample", type=str2bool, default=False)
    parser.add_argument("--train_split_ratio", nargs=3, type=float, default=[0.7, 0.2, 0.1])
    # P4: out-of-distribution hold-out. The frames of the group are dropped
    # right after loading (before normalisation and before the train / valid / test split), see
    # Utils/holdout.py. none = every loaded frame is used, unchanged behaviour.
    parser.add_argument(
        "--holdout",
        type=str,
        default="none",
        choices=holdout.CHOICES,
        help="P4 OOD hold-out: story13 (13 stories), xbay5 (5 X bays), xspan1000 (X span 1000 cm)",
    )

    # model
    parser.add_argument("--pretrain", type=str, default=None)
    parser.add_argument("--model", type=str, default="GraphAutoEncoder")
    parser.add_argument("--mask_rate", type=float, default=0.3)
    parser.add_argument("--masking", type=str, default="fixed", choices=["legacy", "fixed"])
    parser.add_argument("--noise_rate", type=float, default=0.1)
    parser.add_argument("--gnn_num_layers", type=int, default=2)
    parser.add_argument("--head_num", type=int, default=2)
    parser.add_argument("--gnn_hidden_dim", type=int, default=32)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--decoder_hidden_dim", type=int, default=32)
    parser.add_argument("--decoder_layers", type=int, default=2)
    parser.add_argument("--_decoder_head_num", type=int, default=2)
    parser.add_argument("--decoder_type", type=str, default="GAT")
    parser.add_argument("--norm", type=str2bool, default=True)
    parser.add_argument("--act", type=str2bool, default=True)
    parser.add_argument("--position_feature", type=str2bool, default=True)
    parser.add_argument("--position_dim", type=int, default=6)
    # P1 ablation: remove the hinge / backbone attributes (Mn, Mn_neg, momB, momD,
    # momE, rotC, rotD) from the edge attributes and from every node face block after
    # normalisation; node 73 -> 31, edge 11 -> 4 (Utils/feature_layout.py)
    parser.add_argument(
        "--drop_capacity_features",
        type=str2bool,
        default=False,
        help="P1 ablation: drop hinge/backbone capacity features from node and edge inputs",
    )
    # P1b: on top of P1, append the reinforcement ratios (rho_col, rho_top, rho_bot)
    # read from per-frame sidecars <rebar_root>/<dataset>/<model>/rebar.pt; node 31 -> 49,
    # edge 4 -> 7 (Utils/feature_layout.py, Utils/rebar_features.py)
    parser.add_argument(
        "--add_rebar_features",
        type=str2bool,
        default=False,
        help="P1b: append reinforcement ratios from sidecar files (requires --drop_capacity_features True)",
    )
    parser.add_argument(
        "--rebar_root",
        type=str,
        default=None,
        help="P1b: folder holding <dataset>/<model>/rebar.pt sidecars",
    )

    # training
    parser.add_argument("--loss_function", type=str, default="MSE")
    parser.add_argument("--alpha", type=float, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sch_factor", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--epoch_num", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)

    # others
    parser.add_argument("--plot_num", type=int, default=1)
    parser.add_argument("--post_analysis", type=str2bool, default=True,
                        help="reload best model, test CSVs, t-SNE and reconstruction plots after training")
    parser.add_argument("--training_time", type=float, default=0)

    args = parser.parse_args()
    return args


def get_loggings(ckpt_dir):
    logger = logging.getLogger(name="GraphAutoEncoder")
    logger.setLevel(level=logging.INFO)
    # set formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    # console handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    # file handler
    file_handler = logging.FileHandler(os.path.join(ckpt_dir, "record.log"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def set_random_seed(SEED: int):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True


def main(args):
    if args.add_rebar_features and not args.drop_capacity_features:
        raise SystemExit("--add_rebar_features True requires --drop_capacity_features True")
    if args.add_rebar_features and not args.rebar_root:
        raise SystemExit("--add_rebar_features True requires --rebar_root")
    # args, logger setting
    # a brand-new run folder; an existing folder is never reused (see Utils/training.make_run_dir)
    args.ckpt_dir, date_str = make_run_dir(Path(args.ckpt_dir) / args.dataset_name)
    logger = get_loggings(args.ckpt_dir)
    logger.info(f"ckpt_dir: {args.ckpt_dir}")
    logger.info(args)

    # set random seed
    SEED = 731
    set_random_seed(SEED)

    # device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    GPU_name = torch.cuda.get_device_name()
    logger.info(f"My GPU is {GPU_name}\n")

    # dataset
    t_load = time.time()
    dset = dataset.GraphModalDataset(
        root=args.data_root,
        folder=args.dataset_name,
        graph_type=args.whatAsNode,
        data_num=args.data_num,
        other_folders=args.other_datasets,
    )
    logger.info(f"Num of structure graph: {len(dset)}")
    logger.info(f"Dataset loading time: {(time.time() - t_load) / 60:.2f} min")
    # P4: drop the held-out frames before normalisation and before the split
    holdout_info = None
    if args.holdout != "none":
        n_loaded = len(dset.graphs)
        dset.graphs, n_removed = holdout.drop_held_out(dset.graphs, args.holdout)
        holdout_info = {"group": args.holdout, "rule": "{} == {}".format(*holdout.GROUPS[args.holdout]),
                        "n_loaded": n_loaded, "n_removed": n_removed, "n_kept": len(dset.graphs)}
        logger.info(f"holdout {args.holdout}: removed {n_removed} of {n_loaded} frames, {len(dset.graphs)} kept")
    logger.info(f"structure_1 graph data: {dset[0]}\n")

    # normalization
    # y_start, y_finish, target_dict = utils.get_target_index(args.target)
    t_norm = time.time()
    # in place over dset.graphs: the raw frames are released as they are normalised (half the memory)
    dataset_norm, norm_dict = normalization.normalize_graphs_in_place(dset.graphs)
    del dset
    logger.info(f"Normalization time: {(time.time() - t_norm) / 60:.2f} min")
    logger.info(f"Normlization structure_1 graph: {dataset_norm[0]}")
    logger.info(f"Normalized feastures: \n{norm_dict}\n")

    # P1: remove the capacity columns from every graph (pure column selection after normalisation)
    layout = feature_layout.feature_layout(args.drop_capacity_features, args.add_rebar_features)
    if args.drop_capacity_features:
        p1_layout = feature_layout.feature_layout(True)
        for i in range(len(dataset_norm)):  # in place: never two copies of the dataset
            dataset_norm[i] = feature_layout.drop_capacity_features(dataset_norm[i])
        logger.info(
            f"drop_capacity_features: removed node columns {p1_layout['dropped_node_columns']} "
            f"and edge columns {p1_layout['dropped_edge_columns']}; "
            f"node_dim {p1_layout['node_dim']}, edge_dim {p1_layout['edge_dim']}"
        )
    # P1b: append the sidecar reinforcement ratios (normalised by the dataset maxima)
    if args.add_rebar_features:
        t_rebar = time.time()
        rebar_norm = rebar_features.attach_rebar_features(dataset_norm, args.rebar_root)
        norm_dict.update(rebar_norm)
        logger.info(
            f"add_rebar_features: {len(dataset_norm)} sidecars from {args.rebar_root} "
            f"({(time.time() - t_rebar) / 60:.2f} min); norm {rebar_norm}; "
            f"node_dim {dataset_norm[0].x.shape[1]}, edge_dim {dataset_norm[0].edge_attr.shape[1]}"
        )

    # spilt into train_dataset, valid dataset and test dataset
    data_num = len(dataset_norm)
    train_ratio, valid_ratio, test_ratio = args.train_split_ratio
    train_num, valid_num = int(data_num * train_ratio), int(data_num * valid_ratio)
    test_num = data_num - train_num - valid_num
    train_index, valid_index, test_index = random_split(
        list(range(data_num)), [train_num, valid_num, test_num]
    )
    train_dataset = [dataset_norm[i] for i in list(train_index)]
    valid_dataset = [dataset_norm[i] for i in list(valid_index)]
    test_dataset = [dataset_norm[i] for i in list(test_index)]
    logger.info(f"train data: {len(train_dataset)}")
    logger.info(f"valid data: {len(valid_dataset)}")
    logger.info(f"test data: {len(test_dataset)}")
    logger.info("")

    # dataloader
    batch_size = args.batch_size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    miniBatch = next(iter(train_loader))
    logger.info(f"Batch size = {batch_size}")
    logger.info(f"One mini DataBatch for training:\n{miniBatch}")

    # num of features of data.x
    node_dim = dataset_norm[0].x.shape[1]
    edge_dim = dataset_norm[0].edge_attr.shape[1]

    if not args.position_feature:
        args.position_dim = 0

    # save trainig arguments, norm_dict
    args_temp = deepcopy(args)
    args_temp.ckpt_dir = str(args_temp.ckpt_dir)
    if args.drop_capacity_features:
        args_temp.dropped_node_columns = layout["dropped_node_columns"]
        args_temp.dropped_edge_columns = layout["dropped_edge_columns"]
    with open(args.ckpt_dir / "training_args.json", "w") as f:  # w
        json.dump(vars(args_temp), f)

    # kept node / edge feature names, for compatibility checks when loading downstream
    assert layout["node_dim"] == node_dim and layout["edge_dim"] == edge_dim
    with open(args.ckpt_dir / "feature_layout.json", "w") as f:
        json.dump(layout, f, indent=1)

    if holdout_info is not None:
        with open(args.ckpt_dir / "holdout.json", "w") as f:
            json.dump(holdout_info, f, indent=1)

    norm_dict_save = {}
    for key in norm_dict.keys():
        norm_dict_save[key] = norm_dict[key][1]

    with open(args.ckpt_dir / "norm_dict.json", "w") as f:  # w
        json.dump(norm_dict_save, f)

    # save test dataset data path
    test_data_paths = [graph.path for graph in test_dataset]
    with open(args.ckpt_dir / "test_data_path.json", "w") as f:  # w
        json.dump(test_data_paths, f)

    # construct model
    model_constructor_args = {
        "node_dim": node_dim,
        "edge_dim": edge_dim,
        "gnn_num_layers": args.gnn_num_layers,
        "gnn_hidden_dim": args.gnn_hidden_dim,
        "head_num": args.head_num,
        "latent_dim": args.latent_dim,
        "position_dim": args.position_dim,
        "device": device,
        "decoder_hidden_dim": args.decoder_hidden_dim,
        "decoder_layers": args.decoder_layers,
        "decoder_head_num": args._decoder_head_num,
        "norm": args.norm,
        "act": args.act,
        "decoder_type": args.decoder_type,
        "position_feature": args.position_feature,
        "mask_rate": args.mask_rate,
        "masking": args.masking,
    }
    model = globals()[args.model](**model_constructor_args).to(device)
    logger.info(model)

    # loss function
    criterion = globals()[args.loss_function]()

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", factor=args.sch_factor, patience=args.patience, min_lr=1e-4
    )

    start_epoch = 0

    if args.pretrain != None:
        pretrain_path = Path("./Results/") / args.dataset_name / args.pretrain
        model.load_state_dict(torch.load(pretrain_path / "model.pt")["model"])
        optimizer.load_state_dict(torch.load(pretrain_path / "model.pt")["optimizer"])
        start_epoch = torch.load(pretrain_path / "model.pt")["epoch"]
        scheduler.load_state_dict(torch.load(pretrain_path / "model.pt")["scheduler"])
        logger.info(f"Loaded pretrain model: {pretrain_path}")
        logger.info(f"Start epoch: {start_epoch}")
        logger.info(f"loaded learning rate: {optimizer.param_groups[0]['lr']}")

    # acc, loss record
    epochs = args.epoch_num
    loss_record = np.zeros((3, args.epoch_num))
    feature_record = utils.get_metrics_record(epochs, node_dim)
    best_loss = np.inf

    # train
    start_time = time.time()
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        model.train()
        loss_train, elem_train = 0, 0
        skipped_batches = 0
        # for batch in tqdm(train_loader):
        for batch in train_loader:
            batch = batch.to(device)

            y = batch.x.clone().detach()
            x = batch.x.clone().detach()

            output, latent, masked_index = model(
                x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
                batch.ptr,
                args.noise_rate,
            )

            # rows to reconstruct (masked nodes; all nodes when mask_rate=0 with masking=fixed)
            selected = utils.select_reconstruction(
                y, output, masked_index, batch.ptr, args.position_dim
            )
            if selected is None:
                # no node to reconstruct in this batch: no backward, no optimizer step
                skipped_batches += 1
                continue
            output, y = selected

            # calculate loss
            if args.loss_function == "SCE":
                loss = criterion(output, y, args.alpha)
            else:
                loss = criterion(output, y)

            # calculate gradient and back propagation
            # clean the gradient
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # calculate accuracy
            loss_train += loss.item()
            elem_train += 1

            # record each feature loss
            feature_record = utils.record_each_feature_MSE(
                feature_record, epoch, output, y, 0
            )

        # record loss for each epoch
        feature_record = utils.average_each_feature_MSE(
            feature_record, epoch, max(elem_train, 1), 0
        )
        loss_record[0][epoch] = loss_train / elem_train if elem_train else float("nan")

        # Get validation loss
        model.eval()
        with torch.no_grad():
            for t_v, loader in zip([1, 2], [valid_loader, test_loader]):

                loss_valid, elem_valid = 0, 0
                for batch in loader:
                    batch = batch.to(device)

                    y = batch.x.clone().detach()
                    x = batch.x.clone().detach()

                    output, latent, masked_index = model(
                        x,
                        batch.edge_index,
                        batch.edge_attr,
                        batch.batch,
                        batch.ptr,
                        args.noise_rate,
                    )

                    selected = utils.select_reconstruction(
                        y, output, masked_index, batch.ptr, args.position_dim
                    )
                    if selected is None:
                        skipped_batches += 1
                        continue
                    output, y = selected

                    # calculate loss
                    if args.loss_function == "SCE":
                        loss = criterion(output, y, args.alpha)
                    else:
                        loss = criterion(output, y)

                    loss_valid += loss.item()
                    elem_valid += 1

                    # record each feature loss
                    feature_record = utils.record_each_feature_MSE(
                        feature_record, epoch, output, y, t_v
                    )

                # record loss for each epoch
                feature_record = utils.average_each_feature_MSE(
                    feature_record, epoch, max(elem_valid, 1), t_v
                )
                loss_record[t_v][epoch] = loss_valid / elem_valid if elem_valid else float("nan")

        # learning rate scheduler
        scheduler.step(loss_record[1][epoch])

        # calculate b, d, fc mses (face block stride: 11, 4 with --drop_capacity_features,
        # 7 with --add_rebar_features)
        face_width = layout["face_width"]
        if args.position_feature:
            b = 1
            d = 2
            fc = 0
        else:
            b = 8
            d = 9
            fc = 7
        mse_b_train = [feature_record[b + i * face_width][0][epoch] for i in range(6)]
        mse_b_valid = [feature_record[b + i * face_width][1][epoch] for i in range(6)]
        mse_b_test = [feature_record[b + i * face_width][2][epoch] for i in range(6)]
        mse_b = [
            sum(mse_b_train) / len(mse_b_train),
            sum(mse_b_valid) / len(mse_b_valid),
            sum(mse_b_test) / len(mse_b_test),
        ]
        mse_d_train = [feature_record[d + i * face_width][0][epoch] for i in range(6)]
        mse_d_valid = [feature_record[d + i * face_width][1][epoch] for i in range(6)]
        mse_d_test = [feature_record[d + i * face_width][2][epoch] for i in range(6)]
        mse_d = [
            sum(mse_d_train) / len(mse_d_train),
            sum(mse_d_valid) / len(mse_d_valid),
            sum(mse_d_test) / len(mse_d_test),
        ]
        mse_fc_train = [feature_record[fc + i * face_width][0][epoch] for i in range(6)]
        mse_fc_valid = [feature_record[fc + i * face_width][1][epoch] for i in range(6)]
        mse_fc_test = [feature_record[fc + i * face_width][2][epoch] for i in range(6)]
        mse_fc = [
            sum(mse_fc_train) / len(mse_fc_train),
            sum(mse_fc_valid) / len(mse_fc_valid),
            sum(mse_fc_test) / len(mse_fc_test),
        ]

        text = f"Epo: {epoch:03d}, T_Loss: {loss_record[0][epoch]:.6f}, V_Loss: {loss_record[1][epoch]:.6f}, t_Loss: {loss_record[2][epoch]:.6f}, skipped batches (no node to reconstruct): {skipped_batches}, epoch time: {time.time() - epoch_start:.1f} s, peak GPU memory: {torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0:.2f} GiB,\n"
        text += f"Epo: {epoch:03d}, Tarining MSE of b: {mse_b[0]:.6f}, Validation MSE of b: {mse_b[1]:.6f}, Test MSE of b: {mse_b[2]:.6f}, \n"
        text += f"Epo: {epoch:03d}, Tarining MSE of d: {mse_d[0]:.6f}, Validation MSE of d: {mse_d[1]:.6f}, Test MSE of d: {mse_d[2]:.6f}, \n"
        text += f"Epo: {epoch:03d}, Tarining MSE of fc: {mse_fc[0]:.6f}, Validation MSE of fc: {mse_fc[1]:.6f}, Test MSE of fc: {mse_fc[2]:.6f}"
        logger.critical(text)

        # Save model if train_loss is better
        if loss_record[1][epoch] < best_loss:
            best_loss = loss_record[1][epoch]
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "loss": [loss_record[i][epoch] for i in range(3)],
                    "scheduler": scheduler.state_dict(),
                },
                args.ckpt_dir / "model.pt",
            )

            text = f"Trained model saved, valid loss: {best_loss:.6f}"
            logger.critical(text)

    # record
    finish_time = time.time()
    args.training_time = (finish_time - start_time) / 60
    logger.info("")
    logger.info(f"Time spent: {(finish_time - start_time)/60:.2f} min")
    logger.info("Finish time: " + datetime.now().strftime("%b %d, %H:%M:%S"))

    # Save files
    mse_file = args.ckpt_dir / "feature_MSE.txt"
    with open(mse_file, "w") as f:
        for i in range(node_dim):
            f.write(f"feature_{i}:")
            for j in range(3):
                f.write(f"{feature_record[i][j]}")
            f.write("\n")

    loss_file = args.ckpt_dir / "loss.json"
    with open(loss_file, "w") as f:
        json.dump(loss_record.tolist(), f)

    if not args.post_analysis:
        logger.info("post analysis skipped (--post_analysis False)")
        return

    # reload the best model
    model = globals()[args.model](**model_constructor_args).to(device)
    model.load_state_dict(torch.load(args.ckpt_dir / "model.pt")["model"])

    # plot figures
    plot.plot_lossCurve(
        loss_record,
        args.ckpt_dir,
        title=", ".join([args.model, args.loss_function, date_str]),
    )

    # test
    test_num = 0
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            y = batch.x.clone().detach()
            x = batch.x.clone().detach()
            output, latent, masked_index = model(
                x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
                batch.ptr,
                args.noise_rate,
            )

            selected = utils.select_reconstruction(y, output, masked_index, batch.ptr, 0)
            if selected is None:
                continue
            output, y = selected

            if test_num < 10:
                visualize.output_and_truth_2_csv(
                    out=feature_layout.expand_node_features(output),
                    y=feature_layout.expand_node_features(y),
                    ckpt_dir=args.ckpt_dir,
                    dataset_name=args.dataset_name,
                    test_num=test_num,
                    norm_dict=norm_dict,
                    position_feature=args.position_feature,
                    position_dim=args.position_dim,
                )

            test_num += 1

    # visualize graph embedding
    visualize.visualize_graph_embedding(
        model, args.ckpt_dir, train_dataset, "train", norm_dict, args.batch_size
    )
    visualize.visualize_graph_embedding(
        model, args.ckpt_dir, valid_dataset, "valid", norm_dict, args.batch_size
    )
    visualize.visualize_graph_embedding(
        model, args.ckpt_dir, test_dataset, "test", norm_dict, args.batch_size
    )

    # visualize response
    for structure_index in range(args.plot_num):
        visualize.plot_reconstruction(
            model,
            args.ckpt_dir,
            train_dataset,
            "train",
            norm_dict,
            index=structure_index,
            position_feature=args.position_feature,
            position_dim=args.position_dim,
            expand_x=feature_layout.expand_node_features,
        )
        visualize.plot_reconstruction(
            model,
            args.ckpt_dir,
            valid_dataset,
            "valid",
            norm_dict,
            index=structure_index,
            position_feature=args.position_feature,
            position_dim=args.position_dim,
            expand_x=feature_layout.expand_node_features,
        )
        visualize.plot_reconstruction(
            model,
            args.ckpt_dir,
            test_dataset,
            "test",
            norm_dict,
            index=structure_index,
            position_feature=args.position_feature,
            position_dim=args.position_dim,
            expand_x=feature_layout.expand_node_features,
        )


if __name__ == "__main__":

    args = parse_args()
    main(args)
