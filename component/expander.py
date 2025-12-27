import copy
from typing import Union, Optional, List, Set, Dict
import numpy as np
from scipy import sparse as sp
from sklearn.decomposition import TruncatedSVD

import torch
from torch import nn

from .env import ExpansionEnv
from .graph import Graph
from .gnn import GraphConv
from .agent import Agent
import time
import random

class Expander:

    def __init__(self, args, graph: Graph, model: Agent, optimizer,
                 device: Optional[torch.device] = None,
                 max_size: int = 25,
                 k: int = 3,
                 alpha: float = 0.85, 
                 gamma: float = 0.99,):
        self.graph = graph
        self.model = model
        self.optimizer = optimizer
        self.n_nodes = self.graph.n_nodes
        self.max_size = max_size
        self.conv = GraphConv(graph, k, alpha)
        self.gamma = gamma
        self.args = args
        
        if device is None:
            self.device = torch.device('cpu')
        else:
            self.device = device

    def select_lists(self, matrix, n):
        '''
        从训练集中随机选择n个社区
        '''
        num_lists = list(range(len(matrix)))
        while len(num_lists) < n:
            num_lists = num_lists + num_lists
        random_indices = np.random.choice(num_lists, size=n, replace=True)
        selected_lists = [matrix[i] for i in random_indices]
        return selected_lists

    def generateCommunity(self, seeds: List[list[int]], max_size: Optional[int] = None):
        '''
        生成seeds的社区
        '''
        max_size = self.max_size if max_size is None else max_size
        env = ExpansionEnv(self.graph, seeds, max_size)
        self.model.eval()
        isTrain = False
        with torch.no_grad():
            episodes, _ = self._sample_trajectories(env, isTrain)
        return episodes

    def sample_bs_trajectories(self, seeds: List[int], max_size: Optional[int] = None):
        '''
        为seeds中结点生成轨迹
        '''
        max_size = self.max_size if max_size is None else max_size
        env = ExpansionEnv(self.graph, [[s] for s in seeds], max_size)
        isTrain = True
        return self._sample_trajectories(env, isTrain)

    def eval_scores(self, pred_comm: Union[List, Set],
                     true_comm: Union[List, Set]) -> (float, float, float, float):
        """
        计算Precision, Recall, F1 and Jaccard
        """
        intersect = set(true_comm) & set(pred_comm)
        p = len(intersect) / len(pred_comm)
        r = len(intersect) / len(true_comm)
        f = 2 * p * r / (p + r + 1e-9)
        j = len(intersect) / (len(pred_comm) + len(true_comm) - len(intersect))
        return round(p, 4), round(r, 4), round(f, 4), round(j, 4)

    def tianchong(self, rewards, logps):
        '''
        将奖励与对数概率对齐，多余位置填0
        '''
        max_len = max(len(sublist) for sublist in rewards)

        filled_rewards = np.array([np.pad(sublist, (0, max_len - len(sublist)), 'constant') for sublist in rewards])

        # Đảm bảo logps là numpy array để lấy kích thước
        if isinstance(logps, torch.Tensor):
            logps_shape = logps.shape
        else:
            logps_shape = np.array(logps).shape

        rows = logps_shape[0]
        # Lấy kích thước cột từ logps nếu có, hoặc dùng max_len
        cols = logps_shape[1] if len(logps_shape) > 1 and logps_shape[1] > 0 else max_len

        filled_rewards = np.pad(filled_rewards, ((0, rows - len(filled_rewards)), (0, cols - filled_rewards.shape[1])),
                                 'constant')
        return filled_rewards

    # ----------------------------------------------------------------------
    # [CẢI TIẾN 3]: Hàm Tính Độ đo Nội tại (Local Modularity)
    # ----------------------------------------------------------------------
    def calculate_local_modularity(self, com_nodes_new_id: List[int]) -> float:
        """
        Tính Modularity cục bộ (Q) cho cộng đồng hiện tại.
        Chuyển đổi ID MỚI -> ID GỐC (Old ID) trước khi truy cập parentGraph.
        """
        if len(com_nodes_new_id) < 2:
            return 0.0

        # Lấy bản đồ chuyển đổi ID GỐC
        mapping = self.args.new_to_old_node_mapping
        
        # CHUYỂN ID MỚI sang ID GỐC (Old ID)
        com_nodes_old_id = [mapping[n] for n in com_nodes_new_id]
        com_nodes_set_old_id = set(com_nodes_old_id)
        
        G_parent = self.graph.parentGraph # Đối tượng Graph tổng (Sử dụng Old ID)
        
        M = G_parent.adj_mat.nnz // 2
        if M == 0: return 0.0 

        e_in = 0
        sum_d_i = 0
        
        # Lặp qua các node ID GỐC
        for node_old_id in com_nodes_old_id:
            # 1. Tính số cạnh bên trong (e_in)
            neighbors = G_parent.neighbors.get(node_old_id, set()) 
            neighbors_in_com = neighbors & com_nodes_set_old_id
            e_in += len(neighbors_in_com)
            
            # 2. Tính tổng bậc (sum_d_i) trong đồ thị gốc
            sum_d_i += G_parent.degree.get(node_old_id, 0) 
            
        e_in = e_in // 2
        
        try:
            # Công thức Modularity chuẩn: Q = (e_in / M) - ( (sum_d_i / (2M)) ^ 2 ) 
            modularity = (e_in / M) - (sum_d_i / (2 * M))**2
        except ZeroDivisionError:
            return 0.0

        return modularity
    
    # ----------------------------------------------------------------------
    # [CẢI TIẾN 4]: Hàm Huấn luyện với Hybrid Reward
    # ----------------------------------------------------------------------
    def trainReward(self, seeds: List[int], true_coms):
        '''
        Huấn luyện Expander bằng Hybrid Reward.
        '''
        bs = len(seeds)
        self.model.train()
        self.optimizer.zero_grad()
        selected_nodes, logps = self.sample_bs_trajectories(seeds) 

        # Tính Phần thưởng
        rewards_list = []
        # Lấy alpha từ args (đã được detector.py thiết lập)
        alpha = self.args.alpha_hybrid_current 
        gamma = self.gamma
        
        for index in range(len(selected_nodes)):
            com_trajectory = selected_nodes[index]
            true_com = true_coms[index]
            r_hybrid = []
            
            # Khởi tạo cộng đồng ban đầu với seed
            temp_com = [com_trajectory[0]]
            
            # Tính Fscore và Modularity ban đầu
            _, _, prev_fscore, _ = self.eval_scores(temp_com, true_com)
            prev_modularity = self.calculate_local_modularity(temp_com) 
            
            for node in com_trajectory[1:]:
                if node == 'EOS':
                    break 

                # Cập nhật cộng đồng:
                temp_com.append(node)
                
                # 1. Tính Fscore (Độ đo Ngoại lai)
                _, _, current_fscore, _ = self.eval_scores(temp_com, true_com)
                delta_fscore = current_fscore - prev_fscore # Delta Fscore
                
                # 2. Tính Modularity (Độ đo Nội tại)
                current_modularity = self.calculate_local_modularity(temp_com)
                delta_modularity = current_modularity - prev_modularity # Delta Modularity

                # 3. Hybrid Reward: Kết hợp Ngoại lai và Nội tại
                hybrid_reward = (alpha * delta_fscore) + ((1 - alpha) * delta_modularity)
                r_hybrid.append(hybrid_reward)
                
                # Cập nhật cho bước tiếp theo
                prev_fscore = current_fscore
                prev_modularity = current_modularity
                
            # Tính Phần thưởng Lũy tiến (Discounted Return)
            reward_discounted = [np.sum(r_hybrid[i] * (gamma ** np.array(range(i, len(r_hybrid))))) 
                                 for i in range(len(r_hybrid))]
            rewards_list.append(reward_discounted)

        # Đệm và chuyển đổi sang Tensor
        rewards = self.tianchong(rewards_list, logps.detach().cpu().numpy()) 
        rewards = torch.from_numpy(rewards).float().to(self.device)

        # Tính Policy Loss (giữ nguyên logic gốc)
        lengths = torch.LongTensor([len(x) for x in selected_nodes]).to(self.device)
        mask = torch.arange(rewards.size(1), device=self.device,
                             dtype=torch.int64).expand(bs, -1) < (lengths - 1).unsqueeze(1)
        mask = mask.float()
        
        # Policy Gradient Update: Loss = -(Rewards * logps * mask).sum()
        policy_loss = -(rewards * logps * mask).sum()
        loss = policy_loss
        loss.backward()
        self.optimizer.step()


    def train_from_sets(self, episodes: List[List[int]], max_size: Optional[int] = None):
        '''
        教师机制训练
        '''
        max_size = self.max_size if max_size is None else max_size
        self.model.train()
        self.optimizer.zero_grad()
        env = ExpansionEnv(self.graph, [[x[0]] for x in episodes], max_size)
        bs = env.bs
        x_seeds, delta_x_nodes = env.reset()
        z_seeds = self.conv(x_seeds)
        z_nodes = sp.csc_matrix((self.n_nodes, bs), dtype=np.float32)
        episode_logps = [[] for _ in range(bs)]
        episode_values = [[] for _ in range(bs)]
        k = 0
        while not env.done:
            k += 1
            z_nodes += self.conv(delta_x_nodes)
            valid_index = env.valid_index
            *model_inputs, batch_candidates = self._prepare_inputs(valid_index, env.trajectories, z_nodes, z_seeds)
            batch_logits = self.model(*model_inputs)
            logps = []
            actions = []
            for logits, candidates, i in zip(batch_logits, batch_candidates, valid_index):
                valid_candidates = set(candidates) & (set(episodes[i]) - set(env.trajectories[i]))
                if len(valid_candidates) == 0:
                    action = len(candidates)
                else:
                    sub_idx = [idx for idx, v in enumerate(candidates) if v in valid_candidates]
                    action = sub_idx[logits[sub_idx].argmax().item()]
                actions.append(action)
                logps.append(logits[action])
            new_nodes = [x[i] if i < len(x) else 'EOS' for i, x in zip(actions, batch_candidates)]
            delta_x_nodes = env.step(new_nodes, valid_index)
            for i, v1 in zip(valid_index, logps):
                episode_logps[i].append(v1)
        # Stack and Padding
        logps = nn.utils.rnn.pad_sequence([torch.stack(x) for x in episode_logps], batch_first=True)

        lengths = torch.LongTensor([len(x) for x in env.trajectories]).to(self.device)
        mask = torch.arange(logps.size(1), device=self.device,
                             dtype=torch.int64).expand(bs, -1) < (lengths - 1).unsqueeze(1)
        mask = mask.float()
        n = mask.sum()
        policy_loss = -(1 * logps * mask).sum() / n
        policy_loss.backward()
        self.optimizer.step()

    def updateGraphAndFeatAndConv(self, z_nodes, bs, new_nodes):
        '''
        在生成社区阶段，对于新增加的节点，需要更新图与GNN中邻居矩阵
        '''
        oldId = self.args.new_to_old_node_mapping[new_nodes[0]]
        oldIdnodeKego = self.graph.parentGraph.k_ego([oldId], self.args.k_ego_subG)
        start_key = max(self.args.new_to_old_node_mapping.keys()) + 1
        newIDnode_nei = dict()
        for oldIdnode in oldIdnodeKego:
            if oldIdnode not in self.args.old_to_new_node_mapping:
                # newIDnode_nei记录：key:不在当前图中的节点, value:key节点当前图(以及新增节点)中的邻居
                self.args.old_to_new_node_mapping[oldIdnode] = start_key
                self.args.new_to_old_node_mapping[start_key] = oldIdnode
                newIDnode_nei[start_key] = set()
                start_key += 1
        # 测试
        # print("len-newIDnode_nei:", len(newIDnode_nei))
        for newIdNode in newIDnode_nei.keys():
            oldIdnode = self.args.new_to_old_node_mapping[newIdNode]
            for oldIdnei_node in self.graph.parentGraph.neighbors[oldIdnode]:
                if oldIdnei_node in self.args.old_to_new_node_mapping:
                    # 新增加的节点之间可能存在边，这样添加确保不漏掉新增加节点之间的边
                    newIDnode_nei[newIdNode].add(self.args.old_to_new_node_mapping[oldIdnode])
        if len(newIDnode_nei) != 0:
            # 存在新增加的节点，需要更新图，newIDnode_neizh
            self.graph.add_nodes_with_neighbors(newIDnode_nei)
            new_n_nodes = self.graph.n_nodes
            extended_matrix = sp.csc_matrix((new_n_nodes, bs), dtype=np.float32)
            extended_matrix[:self.n_nodes, :] = z_nodes
            z_nodes = extended_matrix
            # 更新 self.n_nodes 以反映新的节点总数
            self.n_nodes = new_n_nodes
            self.conv.updateGraph(self.graph)
        return z_nodes

    def _sample_trajectories(self, env: ExpansionEnv, isTrain):
        '''
        采样轨迹或生成社区
        '''
        bs = env.bs
        # 这里x_seeds = delta_x_nodes，shape=（总结点数,bs）共bs个one-hot向量
        x_seeds, delta_x_nodes = env.reset()
        # z_seeds是经过一个图卷积的x_seeds，形状不变
        z_seeds = self.conv(x_seeds)
        # 创建一个shape=（总结点数,bs）空矩阵
        z_nodes = sp.csc_matrix((self.n_nodes, bs), dtype=np.float32)
        episode_logps = [[] for _ in range(bs)]
        new_nodes = []
        # 这里的条件是对bs个节点扩展是否结束的判断，全部结束时退出循环
        while not env.done:
            # 将每次增加的节点表示加到当前社区中节点表示上，z_nodes为当前社区所有节点的表示
            z_nodes += self.conv(delta_x_nodes)

            if isTrain == False and len(new_nodes) != 0:
                # 如果不是训练过程，每添加一个节点，更新一次图
                z_nodes = self.updateGraphAndFeatAndConv(z_nodes, bs, new_nodes)
                env.updateGraph(self.graph)
                seeds = [env.data[i][0] for i in range(bs)]
                x_seeds = env.make_single_node_encoding(seeds)
                z_seeds = self.conv(x_seeds)

            valid_index = env.valid_index
            *model_inputs, batch_candidates = self._prepare_inputs(valid_index, env.trajectories, z_nodes, z_seeds)
            batch_logits = self.model(*model_inputs)
            actions, logps = self._sample_actions(batch_logits)
            new_nodes = [x[i] if i < len(x) else 'EOS' for i, x in zip(actions, batch_candidates)]
            # 新增加节点初始编码表示 one-hot 向量
            delta_x_nodes = env.step(new_nodes, valid_index)
            # 记录每增加一个节点对应的，对数概率、value、熵
            for i, v1 in zip(valid_index, logps):
                episode_logps[i].append(v1)

        logps = nn.utils.rnn.pad_sequence([torch.stack(x) for x in episode_logps], batch_first=True)

        # 返回最终社区env.trajectories，扩展过程中的对数概率
        return env.trajectories, logps

    def _prepare_inputs(self, valid_index: List[int], trajectories: List[List[int]],
                         z_nodes: sp.csc_matrix, z_seeds: sp.csc_matrix):
        '''
        为expander准备输入，获取动作空间、节有效点表示
        '''
        vals_seed = []
        vals_node = []
        indptr = []
        offset = 0
        batch_candidates = []
        for i in valid_index:
            boundary_nodes = self.graph.outer_boundary(trajectories[i])
            candidate_nodes = list(boundary_nodes)
            # assert len(candidate_nodes)
            involved_nodes = candidate_nodes + trajectories[i]
            batch_candidates.append(candidate_nodes)
            vals_seed.append(z_seeds.T[i, involved_nodes].todense())
            vals_node.append(z_nodes.T[i, involved_nodes].todense())
            indptr.append((offset, offset + len(involved_nodes), offset + len(candidate_nodes)))
            offset += len(involved_nodes)

        vals_seed = np.array(np.concatenate(vals_seed, 1))[0]
        vals_node = np.array(np.concatenate(vals_node, 1))[0]
        vals_seed = torch.from_numpy(vals_seed).to(self.device)
        vals_node = torch.from_numpy(vals_node).to(self.device)
        indptr = np.array(indptr)
        return vals_seed, vals_node, indptr, batch_candidates
    
    def _sample_actions(self, batch_logits: List) -> (List, List):
        '''
        采样动作
        '''
        batch = []
        for logits in batch_logits:
            ps = torch.exp(logits) + 1e-8
            # 进行多项式采样
            try:
                action = torch.multinomial(ps, 1).item()
            except Exception as e:
                # Xử lý ngoại lệ
                action = 0 # Lựa chọn mặc định
            logp = logits[action]
            batch.append([action, logp])
        actions, logps = zip(*batch)
        actions = np.array(actions)
        return actions, logps