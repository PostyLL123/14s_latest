import os
import argparse
import sys
import numpy as np
import pandas as pd
import torch 
import torch.nn as nn # 导入损失函数
from datetime import datetime
from tqdm import tqdm
# import torch.distributed as dist # (分布式训练暂不启用)
import matplotlib.pyplot as plt
import importlib
import random
import wandb

from torch.utils.data import Dataset

from torch.cuda.amp import autocast, GradScaler#使用混合精度加速训练
# --- 1. 设备设置 ---
use_gpu = torch.cuda.is_available()
device = torch.device('cuda' if use_gpu else 'cpu')
print(f"正在使用设备: {device}")

# --- 2. 路径设置 (来自你的代码) ---
# 添加项目根目录到系统路径
project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
    
# --- 3. 导入自定义模块 ---
from utils.commn import save_config, __mkdir__, distributed, get_local_rank, TimeCounter, EarlyStopping
from main.model import build_optimizer, build_model
from main.api.train import train_onepart, valid
# (新导入)
from utils.data_loader import get_train_valid_dataloaders
from utils.data_normalization import create_normalizer, save_normalizer, load_normalizer
from utils.loss_func import custom_loss, TrendAwareLoss
from utils.checkpoint import save_checkpoint, load_checkpoint



def config_to_dict(cfg):
    """Extracts parameters from the config module to upload to WandB"""
    conf_dict = {}
    # Extract standard python variables (skip imports and system vars)
    for key in dir(cfg):
        if not key.startswith('__') and not isinstance(getattr(cfg, key), (type, float, int, str, dict, list)):
            continue
        # Specific dictionaries we want to track
        if key in ['model_cfg', 'data_config', 'loss_config', 'normalize_config']:
            conf_dict[key] = getattr(cfg, key)
        elif isinstance(getattr(cfg, key), (int, float, str, bool)):
            conf_dict[key] = getattr(cfg, key)
    return conf_dict
# ---------------------------------------------------------------------------------------------------------------------------------
# 模块1：参数配置 (来自你的代码)
def __init__():
    parser = argparse.ArgumentParser(description='torch_version enhanced s2s model for 14s wind forecast')

    parser.add_argument('--configs', type=str, default='enhanced_s2s', help='configs of model')
    parser.add_argument('--local rank', type=int, default=0, help='local rank for distributed training') # (暂不启用)
    parser.add_argument('--project', type=str, default='14s', help='project name, 14s, 60min or ....')
    #parser.add_argument('--model_description', type=str, help='the changes of current model')
    parser.add_argument('--use_wandb', action='store_true', help='Enable WandB Logging')
    args = parser.parse_args()
    
    # 动态加载 config
    module_name = 'main.configs.train.' + args.project + '.' + args.configs
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"错误: 无法加载配置文件: {module_name}")
        print(f"请确保 config文件{module_name}存在")
        sys.exit(1)
        
    # (你的原始逻辑)
    # (注意: 你的 config 文件现在会自动创建 work_dir)
    config_save_path = xconfig.work_dir
    save_config(module_name, config_save_path)
    # __mkdir__(os.path.join(xconfig.work_dir, 'model', 'o.pth')) # (config文件已创建 model 目录)
    
    xconfig.logger.info(f'[Work Dir]: {xconfig.work_dir}')
    xconfig.logger.info(f'[Configs]: {module_name}')
    xconfig.logger.info(f'[Configs save path]: {config_save_path}')
    print(f'[Configs]: {module_name}')
    
    # 设置随机种子
    torch.manual_seed(xconfig.rand_seed)
    np.random.seed(xconfig.rand_seed)
    random.seed(xconfig.rand_seed)
    if use_gpu:
        torch.cuda.manual_seed_all(xconfig.rand_seed)

    return xconfig

# ---------------------------------------------------------------------------------------------------------------------------------
# 模块2：标准化
def normalizedata(base_dir, folder_list, x_suffix, y_suffix, device=None):

    print(f"正在从基础目录 '{base_dir}' 加载数据文件夹...")
    
    all_x_data = []
    all_y_data = []
    
    for folder in folder_list:
        # --- (新逻辑) ---
        # 根据文件夹名构建文件名
        x_filename = folder + x_suffix
        y_filename = folder + y_suffix
        # -----------------
        
        x_file_path = os.path.join(base_dir, folder, x_filename)
        y_file_path = os.path.join(base_dir, folder, y_filename)
        
        print(f"  -> 正在加载: {folder}/{x_filename} 和 {folder}/{y_filename}")
        try:
            x_data = np.load(x_file_path)
            y_data = np.load(y_file_path)
            
            # 验证样本数
            if x_data.shape[0] != y_data.shape[0]:
                print(f"  -> 警告: 文件夹 {folder} 中的 X 和 Y 样本数不匹配! 跳过此文件夹。")
                continue
                
            all_x_data.append(x_data)
            all_y_data.append(y_data)
            
        except FileNotFoundError as e:
            print(f"  -> 错误: 找不到文件! {e}。跳过此文件夹。")
        except Exception as e:
            print(f"  -> 加载 {folder} 时出错: {e}。跳过此文件夹。")

    if not all_x_data or not all_y_data:
        raise RuntimeError("未能成功加载任何数据! 请检查 config 中的 'data_config' 路径。")

    # 将所有加载的数据连接成一个大数组
    combined_x = np.concatenate(all_x_data, axis=0)
    combined_y = np.concatenate(all_y_data, axis=0)
    
    return combined_x, combined_y
def normalization(cfg):
    x, y = normalizedata(
        base_dir=cfg.data_config['base_dir'],
        folder_list=cfg.data_config['train_folders'],
        x_suffix=cfg.data_config['x_suffix'], # (修改)
        y_suffix=cfg.data_config['y_suffix'], # (修改)
        device=device
    ) 


    all_x_reshaped = x.reshape(-1, x.shape[-1])
    
    normalizer_all, _ = create_normalizer(
        data=all_x_reshaped,
        method=cfg.normalize_config['method'],
        feature_range=(cfg.normalize_config['feature_range_min'], cfg.normalize_config['feature_range_max'])
    )
    
    # 使用所有目标变量数据创建标准化器
    all_y_reshaped = y.reshape(-1, 1)
    
    target_normalizer, _ = create_normalizer(
        data=all_y_reshaped,
        method=cfg.normalize_config['method'],
        feature_range=(cfg.normalize_config['feature_range_min'], cfg.normalize_config['feature_range_max']))
    

    normalizer_path = os.path.join(cfg.normalize_config['normalizer_save_dir'], f"normalizer_x_{cfg.normalize_config['method']}.pkl")
    save_normalizer(normalizer_all, normalizer_path)
    print(f"全局标准化器已保存至: {normalizer_path}")
    
    target_normalizer_path = os.path.join(cfg.normalize_config['normalizer_save_dir'], f"normalizer_y_{cfg.normalize_config['method']}.pkl")
    save_normalizer(target_normalizer, target_normalizer_path)
    print(f"目标变量标准化器已保存至: {target_normalizer_path}")
    
    # 保存标准化器信息到args中，供后续使用
    cfg.x_normalizer = normalizer_all
    cfg.y_normalizer = target_normalizer


def draw_loss(loss_all,  epoch, cfg, name, val_loss_epochs=None):
    """Plots training vs validation loss and logs to WandB."""
    fig = plt.figure(figsize=(10, 5))
    plt.plot(range(len(loss_all)), loss_all, label='Train Loss')
    plt.plot(range(len(val_loss_epochs)), val_loss_epochs, label='Valid Loss')
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    
    # Save locally
    save_path = os.path.join(cfg.work_dir, 'logs', 'imgs', f'{name}_curve.png')
    __mkdir__(os.path.dirname(save_path))
    plt.savefig(save_path)
    
    # Log to WandB (Master only)
    if cfg.local_rank == 0 and wandb.run is not None:
        wandb.log({"Loss Curve": wandb.Image(fig), "epoch": epoch})
        
    plt.close(fig)

def draw_wind(y_pred, y_true, cfg, epoch):

    """Plots prediction errors and logs to WandB."""
    # 1. Convert to Numpy & CPU
    if torch.is_tensor(y_pred): y_pred = y_pred.detach().cpu().numpy()
    if torch.is_tensor(y_true): y_true = y_true.detach().cpu().numpy()
    
    # 2. Inverse Normalize
    pred_real = cfg.y_normalizer.inverse_transform(y_pred)
    true_real = cfg.y_normalizer.inverse_transform(y_true)
    
    # 3. Calculate Diffs
    pred_diff = np.diff(pred_real, axis=1)
    true_diff = np.diff(true_real, axis=1)
    
    # 4. Flatten
    flat_pred = pred_real.reshape(-1)
    flat_true = true_real.reshape(-1)
    flat_pred_diff = pred_diff.reshape(-1)
    flat_true_diff = true_diff.reshape(-1)
    
    # 5. Metrics
    rmse = np.sqrt(np.mean((flat_pred - flat_true) ** 2))
    mae = np.mean(np.abs(flat_pred - flat_true))
    
    # 6. Plotting
    fig = plt.figure(figsize=(20, 5), dpi=300)
    plt.plot(flat_pred - flat_true, color='k', label='Error (Pred - True)', alpha=0.8, linewidth=1)
    plt.plot(flat_pred_diff - flat_true_diff, color='r', label='Diff Error', alpha=0.5, linewidth=1)
    plt.legend()
    plt.title(f'Epoch {epoch} | RMSE: {rmse:.4f} | MAE: {mae:.4f}', fontsize=14, fontweight='bold')
    
    # Save locally
    save_path = os.path.join(cfg.work_dir, 'logs', 'imgs', f'wind_epoch_{epoch}.png')
    __mkdir__(os.path.dirname(save_path))
    plt.savefig(save_path)
    
    # Log to WandB
    if cfg.local_rank == 0 and wandb.run is not None:
        wandb.log({"Wind Analysis": wandb.Image(fig), "epoch": epoch})
        
    plt.close(fig)




# ---------------------------------------------------------------------------------------------------------------------------------
# 模块4：主函数 (补全)
def main():
    # 1. 导入参数
    if_normalized = True
    cfg = __init__()
    logger = cfg.logger # 获取日志记录器

    # 2. 标准化
    if not if_normalized:
        normalization(cfg)
        exit(0)
    else:
        cfg.x_normalizer = load_normalizer(cfg.normalizer['x'])
        cfg.y_normalizer = load_normalizer(cfg.normalizer['y'])
        


    # --- (!! 关键修正 !!) ---
    # 2. (修正顺序) *首先* 创建 Dataloaders
    #    这会在任何 CUDA 初始化之前创建子进程 (如果 num_workers > 0)
    try:
        logger.info("正在创建 Dataloaders...")####NOTE: dataloader还未加normalization部分
        train_loader, valid_loader = get_train_valid_dataloaders(
            data_config=cfg.data_config, # (使用 data_config)
            batch_size=cfg.batch_size,
            x_normalizer= cfg.x_normalizer,
            y_normalizer= cfg.y_normalizer,
            num_workers=cfg.num_workers
        )
        logger.info(f"Dataloaders 创建成功。")
        logger.info(f"训练集批次数: {len(train_loader)}, 验证集批次数: {len(valid_loader)}")
    except Exception as e:
        logger.error(f"创建 Dataloader 失败: {e}", exc_info=True)
        return

    # --- (!! 关键修正 !!) ---
    # 3. (修正顺序) *现在* 安全地设置设备和初始化 CUDA
    if use_gpu:
        try:
            # (修正) 设置 local_rank，如果提供了的话。
            # DDP 通常需要这个。对于单GPU，设为 0。
            gpu_id = 0 
            if cfg.local_rank != -1:
                gpu_id = cfg.local_rank
            
            torch.cuda.set_device(gpu_id)
            device = torch.device("cuda", gpu_id)
            logger.info(f"已设置使用 GPU: {gpu_id}")
        except Exception as e:
            logger.error(f"设置 GPU 失败: {e}. 回退到 CPU。", exc_info=True)
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
        logger.info("未检测到 GPU，使用 CPU。")
    
    # 4. 导入 main.model 中模型配置，并构建模型
    try:
        logger.info(f"正在构建模型: {cfg.model_cfg.model_name}...")
        # (修正) 假设我们只构建第一个模型 (索引 0)
        model = build_model(cfg.model_cfg)
        model.to(device) # (修正) 将模型移动到设备

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"模型总参数量: {total_params:,}")
        logger.info("模型构建成功并已移动到设备。")
    except Exception as e:
        logger.error(f"构建模型失败: {e}", exc_info=True)
        return
    
    # 5. (可选) 加载预训练模型
    start_epoch = 0
    if cfg.resume_model is not None:
        model, optimizer, scheduler, plan = load_checkpoint(cfg.resume_model, model, optimizer, scheduler)
        start_epoch = plan['epoch']
        cfg.logger.info(f'Resuming training from epoch {start_epoch}')

    elif cfg.pre_model is not None:
        if hasattr(cfg, 'start_epoch'):
            start_epoch = cfg.start_epoch
        model, _, _, _ = load_checkpoint(cfg.pre_model, model)
        cfg.logger.info(f'Loaded pre-trained model from {cfg.pre_model}, starting at epoch {start_epoch}')

    if distributed():
        model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[get_local_rank()],
                output_device=get_local_rank(),
                broadcast_buffers=False,
                find_unused_parameters=False
        )

    # 6. 构建优化器和损失函数
    optimizer, scheduler = build_optimizer(cfg, model)
    if cfg.loss_type == 'custom_loss':
        criterion = custom_loss(r_rmse=cfg.loss_config.r_rmse, r_mae=cfg.loss_config.r_mae, r_mask1=cfg.loss_config.r_mask1,
                                r_mask2=cfg.loss_config.r_mask2, r_smooth=cfg.loss_config.r_smooth,
                                range_min=cfg.loss_config.range_min, range_max=cfg.loss_config.range_max)
    elif cfg.loss_type == 'TrendAwareLoss':
        criterion = TrendAwareLoss(alpha=1.0, beta=2.0, huber_delta=1.5)
    logger.info(f"优化器: {cfg.opt_type}, 调度器: {cfg.scheduler}, 损失函数: {cfg.loss_type}")

    

    if cfg.use_earlystopping:
        early_stopping = EarlyStopping(
            patience=10,     # 容忍10个epoch不下降则停止
            trace_func=cfg.logger.info
        )


    epoch_batch_num = len(train_loader)
    time_counter = TimeCounter(start_epoch, cfg.num_epochs, epoch_batch_num)
    time_counter.reset()


    ############################################################################
    #                            MAIN TRAINING LOOP                            #
    ############################################################################

    batch_num = len(train_loader.batch_sampler)
    cfg.logger.info('{:#^75}'.format(' Data Information '))
    cfg.logger.info(f'[DATA INFO] ||| [All Batch Num] {batch_num} ||| [Batch Size] {cfg.batch_size} ')
    cfg.logger.info('{:#^75}'.format(' Data Information '))
    loss_epochs = []
    loss_batch = []
    val_loss_epochs = []
    best_val_loss = float('inf')


    logger.info(criterion)
    for iepoch in range(start_epoch, cfg.num_epochs):
        cfg.logger.info('{:#^75}'.format(f' [Train Epoch] {iepoch} '))
        model, optimizer, scheduler, loss_item = train_onepart(cfg, model, train_loader, optimizer, scheduler, iepoch, time_counter, criterion)
        #save_file = os.path.join(cfg.work_dir, cfg.project, 'model', 'epoch_{}.pth'.format(iepoch))
        #cfg.logger.info('epoch_{}.pth'.format(iepoch) + ' Saved')
        valid_loss, y_pred, y_true = valid(cfg, model, valid_loader, iepoch, criterion)

        if (iepoch+1) % 1 == 0:
            draw_wind(y_pred, y_true, cfg, iepoch) 

        #plot step loss
        loss_batch.extend(loss_item)
        draw_loss(loss_batch, iepoch, cfg, 'Batches')
        #batch loss
        loss_mean = np.asarray(loss_item).mean()
        loss_epochs.append(loss_mean)
        val_loss_mean = np.asarray(valid_loss).mean()
        val_loss_epochs.append(val_loss_mean)

        if len(loss_epochs) >= 3:
            draw_loss(loss_epochs, iepoch, cfg, 'Epoches', val_loss_epochs)

        cfg.logger.info(
            '[ Epoch %d ] ||| [lr: %.6f] [Loss: %.4f] |||  MaxMemory %dMB' %
            (iepoch,
             optimizer.param_groups[0]['lr'],
             loss_mean,
             torch.cuda.max_memory_allocated(device) / 1024 ** 2))

        if cfg.scheduler == 'StepLR' or cfg.scheduler == 'CosineLR':
            #if iepoch >= cfg.step_size[0]:
            scheduler.step()
        elif cfg.scheduler == 'RLROP':
            scheduler.step(val_loss_mean)
        if val_loss_mean < best_val_loss:
            best_val_loss = val_loss_mean
            save_file = os.path.join(cfg.work_dir, 'best_model', 'best_model_epoch_{}.pth'.format(iepoch))
            save_checkpoint(save_file, model, iepoch, optimizer=optimizer, scheduler=scheduler)
            
            cfg.logger.info(f'Best model saved at epoch {iepoch} with validation loss {best_val_loss:.4f}')

        early_stopping(val_loss_mean)
        
        if early_stopping.early_stop:
            cfg.logger.info("Early stopping triggered! Training stopped.")
            break # 跳出循环，结束训练

    cfg.logger.info('Training Finished!')
if __name__ == '__main__':
    main()

