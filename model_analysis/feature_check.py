import os
import argparse
import sys
import numpy as np
import pandas as pd
import torch 
import torch.nn as nn 
from tqdm import tqdm
import importlib
import random
import matplotlib.pyplot as plt # 用于画图
from pathlib import Path

# --- 1. 路径设置 (保持不变) ---
project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
    
from utils.commn import save_config, __mkdir__
from main.model import build_model
from utils.data_loader import get_test_dataloaders
from utils.data_normalization import load_normalizer
from utils.checkpoint import save_checkpoint, load_checkpoint

# --- 设备设置 ---
use_gpu = torch.cuda.is_available()

# ---------------------------------------------------------------------------------------------------------------------------------
# Config 初始化 (保持不变)
# ---------------------------------------------------------------------------------------------------------------------------------
def __init__():
    parser = argparse.ArgumentParser(description='Feature Importance Analysis')
    # 注意：这里默认使用你的 s2s 配置
    parser.add_argument('--configs', type=str, default='enhanced_s2s', help='configs of model')
    parser.add_argument('--local_rank', type=int, default=-1, help='local rank')
    parser.add_argument('--project', type=str, default='14s', help='project name')
    args = parser.parse_args()
    
    module_name = f'main.configs.test.{args.project}.{args.configs}'
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"!! 错误: 无法加载配置文件: {module_name} !!")
        sys.exit(1)
        
    # 设置随机种子
    torch.manual_seed(xconfig.rand_seed)
    np.random.seed(xconfig.rand_seed)
    random.seed(xconfig.rand_seed)
    if use_gpu:
        torch.cuda.manual_seed_all(xconfig.rand_seed)

    xconfig.local_rank = args.local_rank
    return xconfig

# ---------------------------------------------------------------------------------------------------------------------------------
# (核心修改) 模块: 快速评估函数
# ---------------------------------------------------------------------------------------------------------------------------------
def evaluate_performance(model, dataloader, device, y_normalizer, shuffle_feature_idx=None):
    """
    运行一次完整的推理，计算 RMSE。
    
    Args:
        shuffle_feature_idx (int): 如果不为 None，则在每个 batch 中打乱该特征列的数据。
    """
    model.eval()
    total_mse = 0
    total_samples = 0
    
    # 描述：如果是 None 显示 Baseline，否则显示正在打乱哪个特征
    desc = "Evaluating Baseline" if shuffle_feature_idx is None else f"Shuffling Feat {shuffle_feature_idx}"
    
    # 我们不需要 tqdm 显示进度条，否则循环几十次特征会刷屏，设为 disable=True 或者 False 看需求
    pbar = tqdm(dataloader, desc=desc, leave=False, disable=True) 

    with torch.no_grad():
        for x_batch, y_batch in pbar:
            x_batch = x_batch.to(device).float()
            y_batch = y_batch.to(device).float()
            
            # --- 关键步骤：特征置换 (Permutation) ---
            if shuffle_feature_idx is not None:
                # x_batch shape: (Batch, Seq_Len, Features)
                # 我们在 Batch 维度 (dim 0) 打乱数据
                idx = torch.randperm(x_batch.size(0))
                # 只打乱指定的特征列 (shuffle_feature_idx)
                x_batch[:, :, shuffle_feature_idx] = x_batch[idx, :, shuffle_feature_idx]
            
            # 预测
            predictions = model.predict_autoregressive(x_batch)
            
            # 反归一化 (为了计算真实的物理量误差)
            # 注意：在 GPU 上做反归一化可能会快一点，但为了兼容你的逻辑，这里转 cpu numpy
            pred_np = predictions.cpu().numpy()
            true_np = y_batch.cpu().numpy()
            
            if true_np.ndim == 2: true_np = np.expand_dims(true_np, -1)
            
            pred_unscaled = y_normalizer.inverse_transform(pred_np)
            true_unscaled = y_normalizer.inverse_transform(true_np)
            
            # 计算 Batch 的 Sum Squared Error
            # (N, 14, 1) -> (N, 14)
            diff = pred_unscaled.squeeze(-1) - true_unscaled.squeeze(-1)
            batch_mse_sum = np.sum(diff ** 2)
            
            total_mse += batch_mse_sum
            total_samples += (diff.shape[0] * diff.shape[1]) # N * 14

    # 计算全局 RMSE
    global_rmse = np.sqrt(total_mse / total_samples)
    return global_rmse

# ---------------------------------------------------------------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------------------------------------------------------------
def main():
    # 1. 初始化
    cfg = __init__()
    logger = cfg.logger
    logger.info(">>> 开始特征重要性分析 (Permutation Importance) <<<")
    
    # 2. 数据准备
    cfg.x_normalizer = load_normalizer(cfg.normalizer['x'])
    cfg.y_normalizer = load_normalizer(cfg.normalizer['y'])
    
    test_loader = get_test_dataloaders(
        data_config=cfg.data_config, 
        batch_size=cfg.batch_size, # 建议把 batch_size 调大一点以加快速度
        x_normalizer= cfg.x_normalizer,
        y_normalizer= cfg.y_normalizer,
        num_workers=cfg.num_workers
    )
    
    # 3. 设置设备
    if use_gpu:
        device = torch.device("cuda", 0)
    else:
        device = torch.device("cpu")
        
    # 4. 构建模型并加载权重
    model = build_model(cfg.model_cfg)
    checkpoint_path = cfg.eval_model
    logger.info(f"加载模型权重: {checkpoint_path}")
    model, _, _, _ = load_checkpoint(checkpoint_path, model)
    model = model.to(device)
    
    # 5. 获取特征数量和名称
    # 假设我们从 dataloader 的第一个 batch 拿到特征维度
    dummy_x, _ = next(iter(test_loader))
    num_features = dummy_x.shape[-1]
    logger.info(f"检测到输入特征数量: {num_features}")
    
    # 这里定义你的特征名称，如果没有具体的名称，就用 Feat_0, Feat_1...
    # TODO: 如果你知道具体的物理含义，请手动修改这里！
    feature_names = [
    'residual','high_freq',
    'wspd_mean_10s',       # 10秒平均风速
    'wspd_mean_30s',       # 30秒平均风速
    'wspd_mean_120s',      # 120秒平均风速
    'wspd_change_ratio_5s', # 5秒风速变化率
    'wspd_change_3s',      # 3秒风速变化
    'wspd_change_30s',     # 30秒风速变化
    'wspd_std_120s',       # 120秒风速标准差
    'turb_60s',             # 60秒湍流强度
    'sec_sin_7s', 'sec_cos_7s', 'sec_sin_14s', 'sec_cos_14s',
]
    # 例如: feature_names = ["WindSpeed", "WindDir", "Temp", "Pressure", ...]
    
    # ---------------------------------------------------------
    # 6. 执行特征重要性分析
    # ---------------------------------------------------------
    
    # A. 计算基准误差 (Baseline RMSE)
    logger.info("正在计算基准误差 (Baseline)...")
    baseline_rmse = evaluate_performance(model, test_loader, device, cfg.y_normalizer, shuffle_feature_idx=None)
    logger.info(f"基准 RMSE: {baseline_rmse:.4f}")
    
    importances = []
    
    # B. 逐个特征进行打乱测试
    logger.info("开始逐个特征进行置换测试...")
    for i in range(num_features):
        logger.info(f"正在分析特征 {i}: {feature_names[i]} ...")
        
        # 计算打乱第 i 个特征后的 RMSE
        shuffled_rmse = evaluate_performance(model, test_loader, device, cfg.y_normalizer, shuffle_feature_idx=i)
        
        # 重要性定义：误差增加了多少
        # 增加得越多，说明该特征越重要
        importance_score = shuffled_rmse - baseline_rmse
        importances.append(importance_score)
        
        logger.info(f"  -> Shuffled RMSE: {shuffled_rmse:.4f} | 误差增加 (Importance): {importance_score:.4f}")

    # ---------------------------------------------------------
    # 7. 结果汇总与可视化
    # ---------------------------------------------------------
    importances = np.array(importances)
    
    # 创建 DataFrame 方便查看
    df_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance (RMSE Increase)': importances
    })
    
    # 按重要性降序排列
    df_imp = df_imp.sort_values(by='Importance (RMSE Increase)', ascending=False)
    
    # 打印结果
    print("\n" + "="*50)
    print("特征重要性排名 (基于 RMSE 增加量)")
    print("="*50)
    print(df_imp)
    print("="*50)
    
    # 保存结果到 CSV
    output_dir = Path(checkpoint_path).parent.parent / 'feature_analysis'
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, 'feature_importance.csv')
    df_imp.to_csv(csv_path, index=False)
    logger.info(f"结果已保存至: {csv_path}")

    # 简单建议
    print("\n[分析建议]")
    for idx, row in df_imp.iterrows():
        if row['Importance (RMSE Increase)'] <= 0:
            print(f"⚠️  特征 '{row['Feature']}' 贡献为负或零 (Score: {row['Importance (RMSE Increase)']:.4f}) -> 强烈建议删除")
        elif row['Importance (RMSE Increase)'] < 0.001 * baseline_rmse: # 阈值可以自己定
            print(f"❓ 特征 '{row['Feature']}' 贡献极其微小 -> 可以考虑删除")
    
    # 简单绘图
    plt.figure(figsize=(10, 6))
    plt.barh(df_imp['Feature'], df_imp['Importance (RMSE Increase)'], color='skyblue')
    plt.xlabel('RMSE Increase (Model Deterioration)')
    plt.title('Permutation Feature Importance')
    plt.gca().invert_yaxis() # 也就是把最重要的放在最上面
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'importance_plot.png'))
    logger.info(f"绘图已保存至: {os.path.join(output_dir, 'importance_plot.png')}")

if __name__ == '__main__':
    main()