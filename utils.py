import os
import numpy as np
import torch
import random
from typing import List, Dict, Any


def seed_all(seed):
    '''
    固定随机种子 (Khởi tạo seed)
    '''
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def getFileInfo(type):
    '''
    获取种子节点或真实社区下标
    '''
    seed = []
    filename = f'datasets/{type}'
    with open(filename, 'r') as f:
        for line in f.readlines():
            line = line.strip().split()
            line = list(map(int, line))
            seed.append(line)
    return seed

def getseedsAndtruecom(args, dataset):
    '''
    获取当前数据集选取的种子节点以及对应真实社区的下标
    '''
    dic = {'amazon': 0, 'dblp': 1, 'lj': 2, 'youtube': 3, 'twitter': 4, 'facebook': 5}
    seeds = getFileInfo(f"seed12")[dic[dataset]]
    com_indexs = getFileInfo(f"com_index12")[dic[dataset]]
    return seeds, com_indexs

# Hàm phụ trợ để tạo thư mục 
def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

# ------------------------------------------------------------------
# 1. HÀM GHI LOG METRICS CHÍNH (ĐÃ CẢI TIẾN)
#    Thay thế logic ghi file gốc bằng logic ghi Metrics mới
# ------------------------------------------------------------------

def writerResToFile(args, res: List):
    '''
    [CẢI TIẾN] Ghi kết quả vào file metrics (bao gồm P, R, F, J).
    @param args: Tham số global.
    @param res: [seed, com_index, P, R, F, J]
    '''
    
    # 1. Giải nén kết quả
    seed, comindex, P, R, F, J = res[0], res[1], res[2], res[3], res[4], res[5]
    
    # Lấy thông tin chế độ (Chỉ log giá trị alpha hiện tại)
    alpha_val = args.alpha_hybrid_current 
    
    # Đảm bảo thư mục 'res' tồn tại (dùng args.res_dir nếu có)
    rootDir = getattr(args, 'res_dir', './res') or './res'
    create_directory(rootDir)

    # 2. Ghi File Metrics (Tệp Log Chính)
    # Sử dụng resfileName để phân biệt các lần chạy (ví dụ: sp_cluster)
    metrics_filename = f'{rootDir}/{args.dataset}_{args.resfileName}_metrics.txt'
    
    with open(metrics_filename, 'a') as file:
        log_line = (
            f"Dataset: {args.dataset} | Seed: {seed}, Index: {comindex} | "
            f"Alpha: {alpha_val:.4f} | "
            f"P: {P:.4f}, R: {R:.4f}, F1: {F:.4f}, Jaccard: {J:.4f}\n"
        )
        file.write(log_line)

# ------------------------------------------------------------------
# 2. HÀM WRAPPER GỐC (ĐÃ CHUẨN HÓA)
# ------------------------------------------------------------------

def wr_file(seed, comindex, pred_com, args, P, R, F, J):
    '''
    Hàm wrapper gốc (được sửa để nhận thêm P, R, F, J)
    Gọi hàm ghi metrics chính và ghi file cộng đồng dự đoán gốc.
    '''
    # 1. Ghi Metrics
    # Tạo res từ các tham số để gọi writerResToFile
    res_metrics = [seed, comindex, P, R, F, J]
    writerResToFile(args, res_metrics)
    
    # 2. Ghi file cộng đồng dự đoán gốc (giữ nguyên logic file gốc)
    rootDir = getattr(args, 'res_dir', './res') or './res'
    create_directory(rootDir)
    with open(f'{rootDir}/{args.dataset}_seed.txt', 'a') as file:
        file.write(f"{seed} ")
    with open(f'{rootDir}/{args.dataset}_com_index.txt', 'a') as file:
        file.write(f"{comindex} ")
    with open(f'{rootDir}/{args.dataset}_pred_com.txt', 'a') as file:
        for node in pred_com:
            file.write(f"{node} ")
        file.write("\n")