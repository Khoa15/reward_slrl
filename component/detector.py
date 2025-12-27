import copy
import networkx as nx
import numpy as np
import torch
import time
import sys
import random
from typing import List

from component.agent import Agent 
from torch import optim
from grakel import Graph as gGraph
from grakel.kernels import ShortestPath
from sklearn.cluster import SpectralClustering
from component.expander import Expander 
from component.graph import Graph
from utils import wr_file, writerResToFile 
from sklearn_extra.cluster import KMedoids 

class Detector:
    def __init__(self, args, seed, com_index):
        self.args = args
        self.oldSeed = seed 
        self.com_index = com_index
        
        # 1. Tải dữ liệu
        self.graph, self.coms = self.loadDataset(args.root, args.dataset)
        self.oldKnowcoms = self.coms[-args.train_size:] 
        
        if args.dataset == "twitter":
            fileedge = f"datasets/{self.args.dataset}/{self.args.dataset}-1.90.ungraph.txt"
            G = self.networkx(fileedge)
            self.oldKnowcoms = self.remove_disconnected_communities(self.oldKnowcoms, G)
        
        # 2. Xây dựng đồ thị con và mapping ID
        knowcomSeed_nodes = set([node for com in self.oldKnowcoms for node in com] + [seed])
        self.knowcomSeedGraph, self.old_to_new_node_mapping = self.graph.get_k_layer_subgraph_and_mapping(knowcomSeed_nodes, args.k_ego_subG)
        self.knowcomSeedGraph.setParentGraph(self.graph)
        self.new_to_old_node_mapping = {new_id: old_id for old_id, new_id in self.old_to_new_node_mapping.items()}
        
        self.args.old_to_new_node_mapping = self.old_to_new_node_mapping
        self.args.new_to_old_node_mapping = self.new_to_old_node_mapping

        # 3. Chuẩn hóa ID
        self.knowcoms = [[self.old_to_new_node_mapping[node] for node in coms] for coms in self.oldKnowcoms]
        self.args.max_size = max(len(x) for x in self.knowcoms)
        self.seed_new_id = self.old_to_new_node_mapping[seed]

        # 4. Khởi tạo Expander
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.expander = self.init_expander()
        self.train_comms = self.knowcoms # Mặc định dùng toàn bộ Ck

    def init_expander(self):
        model = Agent(self.args.hidden_size).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.args.g_lr)
        return Expander(self.args, self.knowcomSeedGraph, model, optimizer, self.device, max_size=self.args.max_size)

    def loadDataset(self, root, dataset):
        with open(f'{root}/{dataset}/{dataset}-1.90.ungraph.txt') as fh:
            edges = np.array([[int(i) for i in x.split()] for x in fh.read().strip().split('\n')])
        with open(f'{root}/{dataset}/{dataset}-1.90.cmty.txt') as fh:
            comms = [[int(i) for i in x.split()] for x in fh.read().strip().split('\n')]
        return Graph(edges), comms

    def networkx(self, filename):
        G = nx.Graph()
        with open(filename, 'r') as fin:
            for line in fin:
                data = line.split()
                if data[0] != '#': G.add_edge(int(data[0]), int(data[1]))
        return G

    def remove_disconnected_communities(self, communities, G):
        return [c for c in communities if nx.is_connected(G.subgraph(c))]

    def detect(self):
        """ Thực hiện SLRL Iteration 0 & 1 """
        res = []
        pred_com = [[self.seed_new_id]]
        tic = time.time()
        
        # Gán Alpha Hybrid
        self.args.alpha_hybrid_current = getattr(self.args, 'alpha_hybrid_optimal', 0.75)

        for iter_num in range(2):
            if iter_num != 0:
                self.updateTraincom(pred_com[0]) # Cập nhật tập C_exp
            
            for _ in range(self.args.epochs):
                # Ensure the expander training method exists (helps catch stale modules / typos)
                if not hasattr(self, 'train_expander'):
                    mod = sys.modules.get(self.__class__.__module__)
                    mod_file = getattr(mod, '__file__', 'unknown')
                    available = [a for a in dir(self) if a.startswith('train')]
                    raise AttributeError(f"Detector object has no attribute 'train_expander'. Available methods: {available}. Module file: {mod_file}")
                self.train_expander() 
            
            if iter_num == 1: pred_com = [[self.seed_new_id]]
            
            pred_com = self.expander.generateCommunity(pred_com)
            pred_com = [x[:-1] if x[-1] == 'EOS' else x for x in pred_com]
            oldID_pred_com = [self.new_to_old_node_mapping[node] for node in pred_com[0]]
            
            if iter_num == 0: continue 
            
            # Đánh giá cuối cùng
            true_com_old_id = self.coms[self.com_index]
            P, R, F, J = self.expander.eval_scores(oldID_pred_com, true_com_old_id)
            res = [self.oldSeed, self.com_index, P, R, F, J]
            writerResToFile(self.args, res)
            
            res = [self.oldSeed, self.com_index, P, R, F, J]
            from utils import wr_file

            wr_file(self.oldSeed, self.com_index, oldID_pred_com, self.args, P, R, F, J)
        print(f'Done node {self.oldSeed}! Time: {(time.time() - tic):.2f}s')
        return res

    def train_expander(self):
        """ Huấn luyện với Hybrid Reward (F-score + Modularity) """
        seeds = []
        true_coms = self.select_lists(self.train_comms, self.args.g_batch_size)
        for com in true_coms:
            seeds.append(random.choice(com))

        # RL với Hybrid Reward
        self.expander.trainReward(seeds, true_coms)

        # Teacher Forcing
        tf_comms = random.choices(self.train_comms, k=self.args.g_batch_size)
        tf_trajectories = [self.knowcomSeedGraph.sample_expansion_from_community(x) for x in tf_comms]
        self.expander.train_from_sets(tf_trajectories)

    def select_lists(self, matrix, n):
        num_lists = list(range(len(matrix)))
        while len(num_lists) < n: num_lists += num_lists
        return [matrix[i] for i in np.random.choice(num_lists, size=n, replace=True)]

    def updateTraincom(self, local_structure_com):
        """ Bước 2: Chọn cộng đồng tương tự bằng Spectral Clustering """
        communities_copy = copy.deepcopy(self.knowcoms)
        communities_copy.insert(0, local_structure_com)
        
        # Tính toán độ tương đồng Shortest Path
        G = nx.from_numpy_array(self.knowcomSeedGraph.adj_mat)
        shortest_graph = []
        for com in communities_copy:
            G1 = nx.Graph()
            G1.add_nodes_from(com)
            G1.add_edges_from(G.subgraph(com).edges())
            shortest_graph.append(gGraph(np.array(nx.adjacency_matrix(G1).todense())))
            
        sp = ShortestPath(normalize=True, with_labels=False)
        simi = np.nan_to_num(sp.fit_transform(shortest_graph))
        
        # Phân cụm
        labels = SpectralClustering(n_clusters=self.args.k, affinity='precomputed', assign_labels='discretize').fit_predict(simi)
        
        traincom = [communities_copy[i] for i in range(1, len(labels)) if labels[i] == labels[0]]
        self.train_comms = traincom if len(traincom) > 0 else self.knowcoms