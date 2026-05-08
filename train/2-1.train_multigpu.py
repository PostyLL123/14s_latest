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
import wandb

from torch.utils.data import Dataset

# NOTE: 1. 导入分布式训练和TensorBoard相关库
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter # 导入 TensorBoard

from torch.cuda.amp import autocast, GradScaler

# --- 路径设置 ---
project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
    
# --- 导入自定义模块 ---
from utils.commn import save_config, __mkdir__, distributed, get_local_rank, TimeCounter, EarlyStopping
from main.model import build_optimizer, build_model
from main.api.train import train_onepart, valid
from utils.data_loader import get_train_valid_dataloaders
from utils.data_normalization import create_normalizer, save_normalizer, load_normalizer
from utils.loss_func import custom_loss, TrendAwareLoss, AdvancedTrendLoss
from utils.checkpoint import save_checkpoint, load_checkpoint, load_checkpoint_fine_tuning
from utils.evaluation import calculate_metrics_and_save

# ==============================================================================
# Helper: Convert Config Module to Dict (For WandB)
# ==============================================================================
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
# 模块1：参数配置
def __init__():
    parser = argparse.ArgumentParser(description='torch_version enhanced s2s model for 14s wind forecast')

    parser.add_argument('--configs', type=str, default='mamba_decoder', help='configs of model')
    # NOTE: DDP 启动时通过环境变量传递 local_rank，但也保留参数接收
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
    
    # NOTE: 简单的判断是否为主进程，用于 init 阶段的打印控制
    is_master = int(os.environ.get("RANK", 0)) == 0

    # NOTE: 只有主进程保存 Config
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
    print(f"正在从基础目录 '{base_dir}' 加载数据文件夹...")
    all_x_data = []
    all_y_data = []
    for folder in folder_list:
        x_filename = folder + x_suffix
        y_filename = folder + y_suffix
        x_file_path = os.path.join(base_dir, folder, x_filename)
        y_file_path = os.path.join(base_dir, folder, y_filename)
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
    # NOTE: 这里的 device 设为 None，只在 CPU 处理数据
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
# 模块4：主函数 
def main():
    # NOTE: 2. DDP 环境初始化检测
    # torchrun 会自动设置 LOCAL_RANK, RANK, WORLD_SIZE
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

    # NOTE: 3. 标记是否为主进程 (用于打印日志、保存文件、写TensorBoard)
    is_master = (global_rank == 0)

    # --- WANDB INIT (Master Only) ---


    # 导入参数
    if_normalized = True
    cfg = __init__()
    logger = cfg.logger 
    

    if is_master and cfg.use_wandb:
        # 1. Extract Config Dict
        config_dict = config_to_dict(cfg)
        
        # 2. Read WandB Project and Run Name from Config
        # Default fallback in case config doesn't define them
        wandb_project = getattr(cfg, 'project', 'Wind-Nowcasting-14s') 
        wandb_name = getattr(cfg, 'version', f"{pd.Timestamp.now().strftime('%m%d-%H%M')}")
        
        # 3. Initialize WandB
        wandb.init(
            project=wandb_project + 'mamba_dec',  # Uses config.project (e.g., '14s')
            name=wandb_name,        # Uses config.version (e.g., '9 features')
            config=config_dict,
            entity=None 
        )
        cfg.logger.info(f"WandB Initialized. Project: {wandb_project}, Name: {wandb_name}")
    # 标准化逻辑
    # NOTE: 只有主进程进行计算和保存，防止冲突
    if not if_normalized:
        if is_master:
            normalization(cfg)
        
        # NOTE: 其他进程等待主进程完成标准化文件的保存
        if world_size > 1:
            dist.barrier()
        exit(0) 
    else:
    
        cfg.x_normalizer = load_normalizer(cfg.normalizer['x'])
        cfg.y_normalizer = load_normalizer(cfg.normalizer['y'])
         
    # 创建 Dataloaders
    try:
        if is_master: logger.info("正在创建 Dataloaders...")
        
        # NOTE: 传入 distributed 参数，告诉 Dataloader 使用 DistributedSampler
        train_loader, valid_loader = get_train_valid_dataloaders(
            data_config=cfg.data_config, 
            batch_size=cfg.batch_size, 
            x_normalizer=cfg.x_normalizer,
            y_normalizer=cfg.y_normalizer,
            num_workers=cfg.num_workers,
            pin_memory=True,
            distributed=(world_size > 1) # NOTE: 传入 True 启用 Sampler
        )
        
        if is_master:
            logger.info(f"Dataloaders 创建成功。")
            logger.info(f"训练集批次数(Per GPU): {len(train_loader)}, 验证集批次数: {len(valid_loader)}")
    except Exception as e:
        logger.error(f"创建 Dataloader 失败: {e}", exc_info=True)
        return

    # 构建模型
    try:
        if is_master: logger.info(f"正在构建模型: {cfg.model_cfg.model_name}...")
        
        model = build_model(cfg.model_cfg)
        
        # NOTE: DDP 推荐在多卡训练中使用 SyncBatchNorm
        if world_size > 1:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            
        model.to(device)

        if is_master:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"模型总参数量: {total_params:,}")
    except Exception as e:
        logger.error(f"构建模型失败: {e}", exc_info=True)
        return
    
    print("正在检查模型参数健康状况...")
    has_nan = False
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            print(f"❌ 参数已损坏 (NaN): {name}")
            has_nan = True
        elif torch.isinf(param).any():
            print(f"❌ 参数已损坏 (Inf): {name}")
            has_nan = True
        elif param.abs().max() > 1000: # 权重过大也是危险信号
            print(f"⚠️ 参数数值过大: {name}, Max: {param.abs().max()}")

    if has_nan:
        print("🚨 结论：模型参数里已经有 NaN 了！接着跑必炸。请加载更早的 Checkpoint。")
    else:
        print("✅ 模型参数健康。")
    # 构建优化器和损失函数
    optimizer, scheduler = build_optimizer(cfg, model)
    
    if cfg.loss_type == 'custom_loss':
        criterion = custom_loss(r_rmse=cfg.loss_config.r_rmse, r_mae=cfg.loss_config.r_mae, r_mask1=cfg.loss_config.r_mask1,
                                r_mask2=cfg.loss_config.r_mask2, r_smooth=cfg.loss_config.r_smooth,
                                range_min=cfg.loss_config.range_min, range_max=cfg.loss_config.range_max).to(device)
    elif cfg.loss_type == 'TrendAwareLoss':
        criterion = TrendAwareLoss(alpha=1.0, beta=2.0, huber_delta=1.5).to(device)

    elif cfg.loss_type == 'AdvancedTrendLoss':
        criterion = AdvancedTrendLoss().to(device)
    
    if is_master:
        logger.info(f"优化器: {cfg.opt_type}, 调度器: {cfg.scheduler}, 损失函数: {cfg.loss_type}")

    if cfg.use_earlystopping:
        early_stopping = EarlyStopping(
            patience=10,    
            trace_func=logger.info if is_master else print 
        )


    # 加载预训练模型
    start_epoch = 0
    if cfg.resume_model is not None:
        # NOTE: 增加 map_location 确保加载到当前 GPU
        model, plan = load_checkpoint_fine_tuning(cfg.resume_model, model, optimizer, scheduler)
        model.to(device)
        start_epoch = plan['epoch']
        if is_master: cfg.logger.info(f'Resuming training from epoch {start_epoch}')

    elif cfg.pre_model is not None:
        if hasattr(cfg, 'start_epoch'):
            start_epoch = cfg.start_epoch
        model, _, _, _ = load_checkpoint(cfg.pre_model, model)
        model.to(device)
        if is_master: cfg.logger.info(f'Loaded pre-trained model from {cfg.pre_model}, starting at epoch {start_epoch}')

    if is_master and cfg.use_wandb:
        model_to_watch = model.module if hasattr(model, 'module') else model
        wandb.watch(model_to_watch, log="all", log_freq=100)

    # NOTE: 5. 使用 DDP 包装模型
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False
        )





    epoch_batch_num = len(train_loader)
    time_counter = TimeCounter(start_epoch, cfg.num_epochs, epoch_batch_num)
    time_counter.reset()

    ############################################################################
    #                                MAIN TRAINING LOOP                        #
    ############################################################################

    batch_num = len(train_loader) 
    if is_master:
        cfg.logger.info('{:#^75}'.format(' Data Information '))
        cfg.logger.info(f'[DATA INFO] ||| [Batch Num Per GPU] {batch_num} ||| [Batch Size] {cfg.batch_size} ')
        cfg.logger.info('{:#^75}'.format(' Data Information '))
    
    # 重新实例化 loss (如果是 custom_loss 且包含可学习参数，应该放在 DDP 之前，如果只是函数则无所谓)
    # 这里为了保险起见，保持 device 一致
    if cfg.loss_type == 'custom_loss':
        criterion = custom_loss(r_rmse=cfg.loss_config.r_rmse, r_mae=cfg.loss_config.r_mae, r_mask1=cfg.loss_config.r_mask1,
                                r_mask2=cfg.loss_config.r_mask2, r_smooth=cfg.loss_config.r_smooth,
                                range_min=cfg.loss_config.range_min, range_max=cfg.loss_config.range_max).to(device)

    loss_epochs = []
    val_loss_epochs = []
    best_val_loss = float('inf')

    #criterion = nn.L1Loss()

    for iepoch in range(start_epoch, cfg.num_epochs):
        
        # NOTE: 6. 关键！设置 sampler 的 epoch，保证数据在每个 epoch 被不同地打乱
        if world_size > 1 and hasattr(train_loader, 'sampler'):
            train_loader.sampler.set_epoch(iepoch)

        if is_master:
            cfg.logger.info('{:#^75}'.format(f' [Train Epoch] {iepoch} '))
            
        model, optimizer, scheduler, loss_item = train_onepart(cfg, model, train_loader, optimizer, scheduler, iepoch, time_counter, criterion, is_master)
        
        valid_loss, y_pred, y_true = valid(cfg, model, valid_loader, iepoch, criterion)

        # NOTE: 计算 Loss (这里简化取 Master 卡的 Loss，或者当前卡的平均)
        loss_mean = np.asarray(loss_item).mean()
        val_loss_mean = np.asarray(valid_loss).mean()
        current_lr = optimizer.param_groups[0]['lr']
        
        # NOTE: 7. 主进程负责记录日志到 TensorBoard、绘图和保存
        if is_master:
            '''
            # --- TensorBoard Logging ---
            # 记录 Epoch 级别的 Loss
            writer.add_scalar('Loss/Train_Epoch', loss_mean, iepoch)
            writer.add_scalar('Loss/Valid_Epoch', val_loss_mean, iepoch)
            writer.add_scalar('Learning_Rate', current_lr, iepoch)
            
            # 2. 记录 Batch 级别的 Loss (微观变化，让你刚开始训练就能看到曲线)
            # 即使只跑了几个 batch，刷新网页也能看到点
            if isinstance(loss_item, list):
                for idx, l in enumerate(loss_item):
                    global_step = iepoch * batch_num + idx
                    writer.add_scalar('Loss/Train_Batch', l, global_step)

            # --- B. 记录直方图 (Histograms) - 参数与梯度 ---
            # 建议：不要每个 Epoch 都记，文件会太大。这里设置为每 5 个 Epoch 记录一次。
            # 如果你的总 Epoch 很小（比如小于20），可以改成 (iepoch + 1) % 1 == 0
            
            if (iepoch + 1) % 5 == 0:
                # 获取原始模型 (去除 DDP 包装)
                model_scope = model.module if hasattr(model, 'module') else model
                
                for name, param in model_scope.named_parameters():
                    # 1. 记录权重分布 (Weights)
                    writer.add_histogram(f'Parameters/{name}', param.data, iepoch)
                    
                    # 2. 记录梯度分布 (Gradients)
                    # 只有参与更新的参数才有梯度
                    if param.grad is not None:
                        writer.add_histogram(f'Gradients/{name}', param.grad, iepoch)
            
            # --- C. 强制写入硬盘 (Flush) ---
            # 这一步至关重要，防止数据滞留在内存中导致网页显示 "No scalar data"
            #writer.flush()
            '''
            # ---------------------------

            if (iepoch+1) % 1 == 0:
                draw_wind(y_pred, y_true, cfg, iepoch) 
                log_msg, pred_real, true_real, pred_diff, true_diff = calculate_metrics_and_save(
                        y_pred, 
                        y_true, 
                        cfg, 
                        iepoch
                    )
                    
                    # 打印关键指标
                cfg.logger.info(log_msg)

            # 绘制 matplotlib 静态图 (可选，有了 TensorBoard 其实这个可以减少频率)
            loss_epochs.append(loss_mean)
            val_loss_epochs.append(val_loss_mean)
            if len(loss_epochs) >= 3:
                draw_loss(loss_epochs, iepoch, cfg, 'Epoches', val_loss_epochs)

            cfg.logger.info(
                '[ Epoch %d ] ||| [lr: %.6f] [Loss: %.4f] [Val Loss: %.4f] |||  MaxMemory %dMB' %
                (iepoch,
                 current_lr,
                 loss_mean,
                 val_loss_mean,
                 torch.cuda.max_memory_allocated(device) / 1024 ** 2))

            if val_loss_mean < best_val_loss:
                best_val_loss = val_loss_mean
                save_file = os.path.join(cfg.work_dir, 'best_model', 'best_model.pth'.format(iepoch))
                
                # NOTE: 保存时如果是 DDP 模型，取 model.module
                model_to_save = model.module if world_size > 1 else model
                save_checkpoint(save_file, model_to_save, iepoch, optimizer=optimizer, scheduler=scheduler)
                
                cfg.logger.info(f'Best model saved at epoch {iepoch} with validation loss {best_val_loss:.4f}')

        # 调度器更新
        if cfg.scheduler == 'StepLR' or cfg.scheduler == 'CosineLR':
            scheduler.step()
        elif cfg.scheduler == 'RLROP':
            scheduler.step(val_loss_mean)
            
        # 早停 (简单起见，各卡独立判断，或者由 master 广播)
        if cfg.use_earlystopping:
            early_stopping(val_loss_mean)
            if early_stopping.early_stop:
                if is_master: cfg.logger.info("Early stopping triggered! Training stopped.")
                break 
                
    # NOTE: 8. 关闭 Writer 和 销毁进程组
    if is_master:
        wandb.finish()
        #writer.close() # 关闭 TensorBoard writer
        cfg.logger.info('Training Finished!')
    
    if world_size > 1:
        dist.destroy_process_group()

if __name__ == '__main__':
    main()