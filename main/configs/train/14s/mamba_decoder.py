import numpy as np
import pandas as pd
import os
import copy
import sys
import torch
# --- 路径设置 ---
# 添加项目根目录，以便 utils 等模块能被导入
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.append(project_root)

from utils.logger import create_logger

# 基础工作目录 (所有输出将保存在这里)
# TODO: (请确认) 这是你希望的输出路径
use_wandb = True
project = '14s'
version = 'mamba_dec change data use_last_steps'
config = os.path.basename(__file__)[:-3]

work_dir = os.path.join('/home/bingxing2/home/scx9kwi/posty/model_output/', project, version)
# (确保 work_dir 存在)
if not os.path.exists(work_dir):
    os.makedirs(work_dir, exist_ok=True)
'''




'''
local_rank = 0
# --- 数据路径 ---

# (已修改) 现在使用 data_config 指定文件夹
data_config = {
    # (已修改) 使用你提供的 base_dir
    'base_dir': '/home/bingxing2/home/scx9kwi/posty/data/14s/16-sampled-1s',
    
    # TODO: (重要!) 训练和验证文件夹列表 (请使用你图片中的文件夹名),
    'train_folders': [
        "DATA-16-20240701-0731-add-feature",
        "DATA-16-20240601-0630-add-feature",
        "DATA-16-20240901-0930-add-feature" 
        
    ],
    'val_folders': [
        "DATA-16-20241001-1031-add-feature"],
    
    # (已修改) 指定文件名后缀
    'x_suffix': '_x.npy',
    'y_suffix': '_y.npy'
}

class loss:
    name = 'custom_loss'
    r_rmse = 1
    r_mae = 0.8
    r_mask1 = 1
    r_mask2 = 6
    r_smooth = 0
    range_min = 6
    range_max = 15

loss_config = loss()



# --- 训练设置 ---
# --- 训练设置 ---
start_epoch = 0
num_epochs = 80
batch_size = 1024
num_workers = 64
save_interval = 10 # 每10个epoch保存一次
display_interval = 20 # (在 train.py 中未使用, 但保留)
rand_seed = 2024


# --- 优化器设置 ---
opt_type = 'RMSprop'
learning_rate = 0.00005
weight_decay = 1e-3
scheduler = 'RLROP' # 'StepLR' 或 'CosineLR'
step_size = [50, 80] 

anneal_epochs =  100
final_tf_ratio = 0
initial_tf_ratio = 1

loss_type = 'custom_loss'#'TrendAwareLoss'
# --- 优化器设置 ---

use_earlystopping = True
# --- 模型配置 (ModelCFG) ---
# (注意: 我已重写此类，使其参数与 EnhancedSeq2Seq 匹配)
class ModelCFG:
    n_features: int = 14
    n_labels: int = 1
    input_len: int = 120
    output_len: int = 14
    #batch_size: int = 32
    
    # Transformer & Model Params
    d_model: int = 128
    d_ff: int = 256       # 之前漏了
    n_hiddensize = 128
    num_heads = 4
    num_decoder_layers = 2 # 建议先从2层开始试
    num_encoder_layers = 2
    trans_dropout=0.1
    ff_dropout = 0.1

# --- Mamba (Decoder/Backend) 参数 (新增) ---
    # 用 Mamba 替换原来的 LSTM decoder
    #num_mamba_layers = 4          # Mamba 堆叠层数 (替代原来的 num_decoder_layers)
    d_state: int = 64             # SSM 状态维度 (Mamba 核心参数)
    d_conv: int = 8               # 局部卷积宽度
    expand: int = 4               # 扩展因子
    mamba_drop = 0.05             # Mamba 专用 dropout (通常比较小)
    use_last_steps: int = 30  # 我们想利用最后20个时间步的信息

    teacher_forcing_ratio = 0.0   
    model_name = 'mamba_decoder'



model_cfg = ModelCFG()

# --- 日志记录器 Logger ---
eval_model = None # (保持你原来的逻辑)
resume_model = None#'/home/bingxing2/home/scx9kwi/posty/model_output/14s/mamba_dec change data/best_model/best_model.pth'
pre_model = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/mamba_dec change data use_last_steps/best_model/best_model.pth'
if eval_model is not None:
    # (这似乎是一个错字, 'result_path' 未定义, 改为 'work_dir')
    logger = create_logger(work_dir, 'test_stage_1') 
else:
    logger = create_logger(work_dir, 'Train_stage_1')


#创建模型保存路径
model_save_dir = os.path.join(work_dir, 'model')
if not os.path.exists(model_save_dir):
    os.makedirs(model_save_dir, exist_ok=True)


normalize_config = {
    'method':'standard',
    'feature_range_min': -1,
    'feature_range_max': 1,
    'normalizer_save_dir' : os.path.join(work_dir, 'normalizer')

}


normalizer = {
    'x': normalize_config['normalizer_save_dir'] + '/normalizer_x_standard.pkl',
    'y': normalize_config['normalizer_save_dir'] + '/normalizer_y_standard.pkl'
}
