import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
import random
import os
from os.path import join
from tqdm import tqdm


# for pretrained model and modal prediction
class GraphModalDataset(Dataset):
    def __init__(
        self, folder="test", graph_type="NodeAsNode", data_num=1000, other_folders=[],
        root="./Data/",
    ):
        self.root = root
        folder = join(self.root, folder)
        other_folders = [
            join(self.root, other_folder) for other_folder in other_folders
        ]
        self.folder = folder
        self.other_folders = other_folders
        self.data_num = data_num
        self.graphs = self.load(self.folder, graph_type, data_num)

    def load(self, folder, graph_type, data_num):

        graphs = []

        random.seed(731)
        all_folders = os.listdir(folder)
        all_folders = [join(folder, f) for f in all_folders]
        for other_folder in self.other_folders:
            other_folders = os.listdir(other_folder)
            other_folders = [join(other_folder, f) for f in other_folders]
            all_folders += other_folders
        random.shuffle(all_folders)
        selected_folders = all_folders[:data_num]
        for folder_name in tqdm(selected_folders):

            graph_path = join(folder_name, f"structure_graph_{graph_type}.pt")
            if os.path.exists(graph_path) == False:
                print(f"There's no {graph_path}!")
                continue

            graph = torch.load(graph_path)
            graphs.append(graph)

        return graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, i):
        return self.graphs[i]


# For Static Analysis
class StaticDataset(Dataset):
    def __init__(
        self, folder="test", graph_type="NodeAsNode", data_num=1000, other_folders=[]
    ):
        self.root = "./Data/"
        folder = join(self.root, folder)
        other_folders = [folder_name + "_static" for folder_name in other_folders]
        other_folders = [
            join(self.root, other_folder) for other_folder in other_folders
        ]
        self.folder = folder
        self.other_folders = other_folders
        self.data_num = data_num
        self.graphs = self.load(self.folder, graph_type, data_num)

    def load(self, folder, graph_type, data_num):
        graphs = []

        random.seed(731)
        all_folders = os.listdir(folder)
        all_folders = [join(folder, f) for f in all_folders]
        for other_folder in self.other_folders:
            other_folders = os.listdir(other_folder)
            other_folders = [join(other_folder, f) for f in other_folders]
            all_folders += other_folders
        random.shuffle(all_folders)
        selected_folders = all_folders[:data_num]
        for folder_name in tqdm(selected_folders):
            graph_path = join(folder_name, f"structure_graph_{graph_type}_static.pt")
            if os.path.exists(graph_path) == False:
                print(f"There's no {graph_path}!")
                continue

            graph = torch.load(graph_path)

            # y value to abs
            graph.y = torch.abs(graph.y)

            # x and y load
            graph.load = torch.zeros((1, 2))
            graph.load[0, 0] = graph.x_load
            graph.load[0, 1] = graph.y_load

            # changed the path
            graph.path = graph_path

            graphs.append(graph)

        return graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, i):
        return self.graphs[i]
