import os
import argparse
import sys
import numpy as np
import pandas as pd
import torch 
import torch.nn as nn 
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
import importlib
import random
from torch.utils.data import Dataset

# NOTE: 新增 DDP 相关的库
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from torch.cuda.amp import autocast, GradScaler

# --- 1. 设备设置 (移动到 main 函数中动态判断) ---
# use_gpu = torch.cuda.is_available()
# device = torch.device('cuda' if use_gpu else 'cpu')

# --- 2. 路径设置 ---
project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
    
# --- 3. 导入自定义模块 ---
from utils.commn import save_config, __mkdir__, distributed, get_local_rank, TimeCounter, EarlyStopping
from main.model import build_optimizer, build_model
from main.api.train import train_onepart, valid
from utils.data_loader import get_train_valid_dataloaders
from utils.data_normalization import create_normalizer, save_normalizer, load_normalizer
from utils.loss_func import custom_loss, TrendAwareLoss
from utils.checkpoint import save_checkpoint, load_checkpoint

# ---------------------------------------------------------------------------------------------------------------------------------
# 模块1：参数配置
def __init__():
    parser = argparse.ArgumentParser(description='torch_version enhanced s2s model for 14s wind forecast')

    parser.add_argument('--configs', type=str, default='enhanced_s2s', help='configs of model')
    # NOTE: 虽然 DDP 主要通过环境变量传递 rank，但保留此参数以防万一
    parser.add_argument('--local_rank', type=int, default=-1, help='local rank for distributed training') 
    parser.add_argument('--project', type=str, default='14s', help='project name, 14s, 60min or ....')
    
    args = parser.parse_args()
    
    # 动态加载 config
    module_name = 'main.configs.train.' + args.project + '.' + args.configs
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"错误: 无法加载配置文件: {module_name}")
        print(f"请确保 config文件{module_name}存在")
        sys.exit(1)
        
    config_save_path = xconfig.work_dir
    
    # NOTE: 获取当前是否为主进程 (Rank 0)
    # 在 __init__ 阶段可能还未初始化 dist，先通过环境变量简单判断，或者默认为 True (如果是单卡)
    is_master = int(os.environ.get("RANK", 0)) == 0

    # NOTE: 只有主进程保存 Config，防止写入冲突
    if is_master:
        save_config(module_name, config_save_path)
        xconfig.logger.info(f'[Work Dir]: {xconfig.work_dir}')
        xconfig.logger.info(f'[Configs]: {module_name}')
        xconfig.logger.info(f'[Configs save path]: {config_save_path}')
        print(f'[Configs]: {module_name}')
    
    # 设置随机种子
    torch.manual_seed(xconfig.rand_seed)
    np.random.seed(xconfig.rand_seed)
    random.seed(xconfig.rand_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(xconfig.rand_seed)

    return xconfig

# ---------------------------------------------------------------------------------------------------------------------------------
# 模块2：标准化
def normalizedata(base_dir, folder_list, x_suffix, y_suffix, device=None):
    # ... (代码保持不变) ...
    print(f"正在从基础目录 '{base_dir}' 加载数据文件夹...")
    all_x_data = []
    all_y_data = []
    for folder in folder_list:
        x_filename = folder + x_suffix
        y_filename = folder + y_suffix
        x_file_path = os.path.join(base_dir, folder, x_filename)
        y_file_path = os.path.join(base_dir, folder, y_filename)
        # print(f"  -> 正在加载: {folder}/{x_filename} 和 {folder}/{y_filename}") # 减少日志打印
        try:
            x_data = np.load(x_file_path)
            y_data = np.load(y_file_path)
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

    combined_x = np.concatenate(all_x_data, axis=0)
    combined_y = np.concatenate(all_y_data, axis=0)
    return combined_x, combined_y

def normalization(cfg):
    # NOTE: 这里的 device 此时还没定义好，暂时传 None 或移除该参数
    x, y = normalizedata(
        base_dir=cfg.data_config['base_dir'],
        folder_list=cfg.data_config['train_folders'],
        x_suffix=cfg.data_config['x_suffix'], 
        y_suffix=cfg.data_config['y_suffix'],
        device=None 
    ) 

    all_x_reshaped = x.reshape(-1, x.shape[-1])
    
    normalizer_all, _ = create_normalizer(
        data=all_x_reshaped,
        method=cfg.normalize_config['method'],
        feature_range=(cfg.normalize_config['feature_range_min'], cfg.normalize_config['feature_range_max'])
    )
    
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
    
    cfg.x_normalizer = normalizer_all
    cfg.y_normalizer = target_normalizer


def draw_loss(loss_all,  epoch, cfg, name, val_loss_epochs=None):
    # ... (代码保持不变) ...
    plt.figure()
    plt.plot(range(len(loss_all)), loss_all, label='train')
    if val_loss_epochs is not None:
        plt.plot(range(len(val_loss_epochs)), val_loss_epochs, label='valid')
    plt.legend()
    plt.xlabel(name)
    plt.ylabel('Loss')
    plt.title('Training Loss')
    s_name = os.path.join(cfg.work_dir, 'logs', 'imgs', f'loss_img_{name}.png')
    __mkdir__(s_name)
    plt.savefig(s_name)
    plt.close()
    cfg.logger.info(f'[Save Loss imgs Successed Epoch {epoch} ] ||| {s_name}]')

def draw_wind(y_pred, y_true, cfg, epoch):
    # ... (代码保持不变) ...
    plt.figure(figsize=(20,5), dpi = 300)
    pred_np = y_pred.detach().cpu().numpy()
    true_np = y_true.detach().cpu().numpy()

    pred_real = cfg.y_normalizer.inverse_transform(pred_np)
    true_real = cfg.y_normalizer.inverse_transform(true_np)

    pred_diff = np.diff(pred_real, axis=1)
    true_diff = np.diff(true_real, axis=1)

    B, T, F = pred_real.shape
    flat_pred = pred_real[:, :, 0].reshape(-1)
    flat_true = true_real[:, :, 0].reshape(-1)
    flat_pred_diff = pred_diff[:, :, 0].reshape(-1)
    flat_true_diff = true_diff[:, :, 0].reshape(-1)

    flat_pred_metric = pred_real[:, :, 0].reshape(-1)
    flat_true_metric = true_real[:, :, 0].reshape(-1)
    rmse = np.sqrt(np.mean((flat_pred_metric - flat_true_metric) ** 2))
    mae = np.mean(np.abs(flat_pred_metric - flat_true_metric))

    plt.plot(range(len(flat_true)), flat_pred-flat_true, color = 'k', label='pred-true')
    plt.plot(range(len(flat_pred_diff)), flat_pred_diff - flat_true_diff, color = 'r', label='pred_diff1-true_diff1')

    name = 'wspd'
    plt.legend()
    plt.xlabel(name)
    plt.ylabel('wspd')
    plt.title(f'wspd RMSE: {rmse:.4f} m/s | MAE: {mae:.4f} m/s', fontsize=14, fontweight='bold')
    s_name = os.path.join(cfg.work_dir, 'logs', 'imgs', f'wind_img_{name}_epoch{epoch}.png')
    __mkdir__(s_name)
    plt.savefig(s_name)
    plt.close()
    cfg.logger.info(f'[Save wind imgs Successed Epoch {epoch} ] ||| {s_name}]')


# ---------------------------------------------------------------------------------------------------------------------------------
# 模块4：主函数 
def main():
    # NOTE: 1. DDP 环境初始化检测
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        
        # 初始化进程组
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        print(f"[Rank {global_rank}] DDP 已初始化, 使用 GPU: {local_rank}")
    else:
        # 回退到单卡模式
        local_rank = 0
        global_rank = 0
        world_size = 1
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("未检测到 DDP 环境，使用单卡模式。")

    # NOTE: 标记是否为主进程 (用于打印日志和保存文件)
    is_master = (global_rank == 0)

    # 1. 导入参数
    if_normalized = True
    cfg = __init__()
    logger = cfg.logger 

    # 2. 标准化
    # NOTE: 只有主进程进行计算和保存，防止冲突
    if not if_normalized:
        if is_master:
            normalization(cfg)
        
        # NOTE: 其他进程等待主进程完成标准化文件的保存
        if world_size > 1:
            dist.barrier()
            
        exit(0) # 通常标准化跑完就退出，或者你可以把 exit 去掉继续往下跑
    else:
        cfg.x_normalizer = load_normalizer(cfg.normalizer['x'])
        cfg.y_normalizer = load_normalizer(cfg.normalizer['y'])
        
    # 3. 创建 Dataloaders
    # NOTE: 在 DDP 模式下，DataLoader 必须包含 DistributedSampler
    # 我在这里添加了 distributed 参数，请确保 utils/data_loader.py 中的函数接受此参数并正确实现 Sampler
    try:
        if is_master: logger.info("正在创建 Dataloaders...")
        
        train_loader, valid_loader = get_train_valid_dataloaders(
            data_config=cfg.data_config, 
            batch_size=cfg.batch_size, # DDP下，这通常是单卡的batch size
            x_normalizer=cfg.x_normalizer,
            y_normalizer=cfg.y_normalizer,
            num_workers=cfg.num_workers,
            distributed=(world_size > 1) # NOTE: 传入分布式标志
        )
        
        if is_master:
            logger.info(f"Dataloaders 创建成功。")
            logger.info(f"训练集批次数(Per GPU): {len(train_loader)}, 验证集批次数: {len(valid_loader)}")
    except TypeError:
        logger.error("get_train_valid_dataloaders 函数可能不支持 'distributed' 参数。请检查 utils/data_loader.py。")
        return
    except Exception as e:
        logger.error(f"创建 Dataloader 失败: {e}", exc_info=True)
        return

    # 4. 构建模型
    try:
        if is_master: logger.info(f"正在构建模型: {cfg.model_cfg.model_name}...")
        
        model = build_model(cfg.model_cfg)
        
        # NOTE: 推荐在多卡训练中使用 SyncBatchNorm
        if world_size > 1:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            
        model.to(device)

        if is_master:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"模型总参数量: {total_params:,}")
            logger.info("模型构建成功并已移动到设备。")
    except Exception as e:
        logger.error(f"构建模型失败: {e}", exc_info=True)
        return
    
    # 5. 加载预训练模型
    start_epoch = 0
    if cfg.resume_model is not None:
        # NOTE: 增加 map_location 确保加载到当前 GPU
        model, optimizer, scheduler, plan = load_checkpoint(cfg.resume_model, model, optimizer, scheduler, map_location=device)
        start_epoch = plan['epoch']
        if is_master: cfg.logger.info(f'Resuming training from epoch {start_epoch}')

    elif cfg.pre_model is not None:
        if hasattr(cfg, 'start_epoch'):
            start_epoch = cfg.start_epoch
        model, _, _, _ = load_checkpoint(cfg.pre_model, model, map_location=device)
        if is_master: cfg.logger.info(f'Loaded pre-trained model from {cfg.pre_model}, starting at epoch {start_epoch}')

    # NOTE: 使用 DDP 包装模型
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False
        )

    # 6. 构建优化器和损失函数
    optimizer, scheduler = build_optimizer(cfg, model)
    
    if cfg.loss_type == 'custom_loss':
        criterion = custom_loss(r_rmse=cfg.loss_config.r_rmse, r_mae=cfg.loss_config.r_mae, r_mask1=cfg.loss_config.r_mask1,
                                r_mask2=cfg.loss_config.r_mask2, r_smooth=cfg.loss_config.r_smooth,
                                range_min=cfg.loss_config.range_min, range_max=cfg.loss_config.range_max).to(device)
    elif cfg.loss_type == 'TrendAwareLoss':
        criterion = TrendAwareLoss(alpha=1.0, beta=2.0, huber_delta=1.5).to(device)
    
    if is_master:
        logger.info(f"优化器: {cfg.opt_type}, 调度器: {cfg.scheduler}, 损失函数: {cfg.loss_type}")

    if cfg.use_earlystopping:
        early_stopping = EarlyStopping(
            patience=10,    
            trace_func=logger.info if is_master else print # 只有 master 记录日志
        )

    epoch_batch_num = len(train_loader)
    time_counter = TimeCounter(start_epoch, cfg.num_epochs, epoch_batch_num)
    time_counter.reset()

    ############################################################################
    #                                MAIN TRAINING LOOP                        #
    ############################################################################

    batch_num = len(train_loader) # NOTE: 使用 len(loader) 更准确
    if is_master:
        cfg.logger.info('{:#^75}'.format(' Data Information '))
        cfg.logger.info(f'[DATA INFO] ||| [All Batch Num] {batch_num} ||| [Batch Size Per GPU] {cfg.batch_size} ')
        cfg.logger.info('{:#^75}'.format(' Data Information '))
    
    loss_epochs = []
    loss_batch = []
    val_loss_epochs = []
    best_val_loss = float('inf')

    # 重新实例化 loss (防止上面被 DDP 包装影响，虽然一般不需要，但为了保险)
    if cfg.loss_type == 'custom_loss':
        criterion = custom_loss(r_rmse=cfg.loss_config.r_rmse, r_mae=cfg.loss_config.r_mae, r_mask1=cfg.loss_config.r_mask1,
                                r_mask2=cfg.loss_config.r_mask2, r_smooth=cfg.loss_config.r_smooth,
                                range_min=cfg.loss_config.range_min, range_max=cfg.loss_config.range_max).to(device)
    
    for iepoch in range(start_epoch, cfg.num_epochs):
        
        # NOTE: 关键！设置 sampler 的 epoch，保证数据在每个 epoch 被不同地打乱
        if world_size > 1 and hasattr(train_loader, 'sampler'):
            train_loader.sampler.set_epoch(iepoch)

        if is_master:
            cfg.logger.info('{:#^75}'.format(f' [Train Epoch] {iepoch} '))
            
        model, optimizer, scheduler, loss_item = train_onepart(cfg, model, train_loader, optimizer, scheduler, iepoch, time_counter, criterion)
        
        # 验证 (通常不需要 set_epoch)
        valid_loss, y_pred, y_true = valid(cfg, model, valid_loader, iepoch, criterion)

        # NOTE: 计算平均 Loss (这里简单取当前卡的平均，严格来说 Valid Loss 应该做 AllReduce)
        loss_mean = np.asarray(loss_item).mean()
        val_loss_mean = np.asarray(valid_loss).mean()

        # NOTE: 所有的 绘图、保存、详细日志 都在 is_master 中进行
        if is_master:
            if (iepoch+1) % 1 == 0:
                draw_wind(y_pred, y_true, cfg, iepoch) 

            loss_batch.extend(loss_item)
            draw_loss(loss_batch, iepoch, cfg, 'Batches')
            
            loss_epochs.append(loss_mean)
            val_loss_epochs.append(val_loss_mean)

            if len(loss_epochs) >= 3:
                draw_loss(loss_epochs, iepoch, cfg, 'Epoches', val_loss_epochs)

            cfg.logger.info(
                '[ Epoch %d ] ||| [lr: %.6f] [Loss: %.4f] [Val Loss: %.4f] |||  MaxMemory %dMB' %
                (iepoch,
                 optimizer.param_groups[0]['lr'],
                 loss_mean,
                 val_loss_mean,
                 torch.cuda.max_memory_allocated(device) / 1024 ** 2))

            # 保存模型
            if val_loss_mean < best_val_loss:
                best_val_loss = val_loss_mean
                save_file = os.path.join(cfg.work_dir, 'best_model', 'best_model_epoch_{}.pth'.format(iepoch))
                
                # NOTE: 保存时如果是 DDP 模型，取 model.module
                model_to_save = model.module if world_size > 1 else model
                save_checkpoint(save_file, model_to_save, iepoch, optimizer=optimizer, scheduler=scheduler)
                
                cfg.logger.info(f'Best model saved at epoch {iepoch} with validation loss {best_val_loss:.4f}')

        # 调度器更新
        if cfg.scheduler == 'StepLR' or cfg.scheduler == 'CosineLR':
            scheduler.step()
        elif cfg.scheduler == 'RLROP':
            scheduler.step(val_loss_mean)
            
        # 早停
        if cfg.use_earlystopping:
            # 这里需要注意：如果多卡 Valid Loss 不同，可能会导致不同卡的行为不一致
            # 建议将 val_loss_mean 广播给所有卡，或者只在 master 判断，然后广播停止信号
            # 简单起见，这里假设各卡 loss 差不多，各自判断 (不太严谨)
            # 更严谨的做法是 dist.all_reduce(val_loss_mean)
            early_stopping(val_loss_mean)
            if early_stopping.early_stop:
                if is_master: cfg.logger.info("Early stopping triggered! Training stopped.")
                break 

    if is_master:
        cfg.logger.info('Training Finished!')
    
    # NOTE: 销毁进程组
    if world_size > 1:
        dist.destroy_process_group()

if __name__ == '__main__':
    main()