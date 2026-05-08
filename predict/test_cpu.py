import os
import argparse
import sys
import numpy as np
import torch 
import torch.nn as nn 
import time
import psutil 
from tqdm import tqdm
import importlib
import random
from pathlib import Path

# --- 1. 路径设置 ---
project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
    
# --- 2. 导入自定义模块 ---
from utils.commn import save_config
from main.model import build_model
from utils.data_loader import get_test_dataloaders
from utils.data_normalization import load_normalizer
from utils.checkpoint import load_checkpoint

# ---------------------------------------------------------------------------------------------------------------------------------
# Config 初始化
# ---------------------------------------------------------------------------------------------------------------------------------
def init_config():
    parser = argparse.ArgumentParser(description='Real-time (Batch=1) CPU Benchmark')
    parser.add_argument('--configs', type=str, default='enhanced_s2s', help='configs of model')
    parser.add_argument('--project', type=str, default='14s', help='project name')
    
    # 测试参数
    parser.add_argument('--test_samples', type=int, default=1000, help='测试多少次推理 (默认1000次)')
    parser.add_argument('--cpu_threads', type=int, default=1, help='限制CPU线程数 (实时推理通常设为1或2)')
    
    args = parser.parse_args()
    
    module_name = f'main.configs.test.{args.project}.{args.configs}'
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"!! 错误: 无法加载配置文件: {module_name}")
        sys.exit(1)
        
    xconfig.logger.info(f'[Work Dir]: {xconfig.work_dir}')
    
    # 注入参数
    xconfig.test_samples = args.test_samples
    xconfig.cpu_threads = args.cpu_threads
    
    # 设置随机种子
    torch.manual_seed(xconfig.rand_seed)
    np.random.seed(xconfig.rand_seed)
    random.seed(xconfig.rand_seed)
    
    return xconfig

# ---------------------------------------------------------------------------------------------------------------------------------
# 纯单样本性能测试函数
# ---------------------------------------------------------------------------------------------------------------------------------
def run_realtime_benchmark(model, dataloader, device, limit_samples, logger):
    model.eval()
    
    # 性能统计容器
    latencies = []       # 记录每次请求耗时
    memory_usage = []    # 记录内存
    
    # 确定测试次数
    total_dataset_samples = len(dataloader.dataset)
    # dataloader 的 batch_size 已经被我们强制设为 1 了
    
    if limit_samples != -1:
        max_iters = min(limit_samples, total_dataset_samples)
        desc = f"Real-time Sim ({max_iters} requests)"
    else:
        max_iters = total_dataset_samples
        desc = "Real-time Sim (Full)"
        
    logger.info(f"--- 开始实时部署模拟 (Batch Size = 1) ---")
    logger.info(f"计划执行推理次数: {max_iters}")
    
    process = psutil.Process(os.getpid())
    
    # --- 1. 预热 (Warm-up) ---
    logger.info("🔥 正在预热 (跑 10 次)...")
    iter_loader = iter(dataloader)
    dummy_x, _ = next(iter_loader)
    dummy_x = dummy_x.to(device).float()
    
    with torch.no_grad():
        for _ in range(10): 
            model.predict_autoregressive(dummy_x)
    
    # --- 2. 正式测试 ---
    # 既然是模拟实时，我们不需要 tqdm 的平滑，我们需要看到真实的顿挫，
    # 但为了进度展示，还是保留 tqdm，只是不让它影响性能太多
    pbar = tqdm(dataloader, desc=desc, total=max_iters)
    
    with torch.no_grad():
        for i, (x_batch, _) in enumerate(pbar):
            if i >= max_iters:
                break
            
            x_batch = x_batch.to(device).float()
            
            # 确保输入真的是 batch=1
            if x_batch.size(0) != 1:
                x_batch = x_batch[0:1]

            # --- 计时开始 (高精度) ---
            t0 = time.perf_counter()
            
            # 执行推理
            _ = model.predict_autoregressive(x_batch)
            
            # --- 计时结束 ---
            t1 = time.perf_counter()
            
            latency_ms = (t1 - t0) * 1000
            latencies.append(latency_ms)
            
            # 抽样记录内存 (每 50 次记录一次，减少干扰)
            if i % 50 == 0:
                mem_mb = process.memory_info().rss / 1024 / 1024
                memory_usage.append(mem_mb)
            
            # 实时显示当前的延迟
            pbar.set_postfix({'Lat': f'{latency_ms:.2f}ms'})

    # --- 3. 生成详细报告 ---
    avg_latency = np.mean(latencies)
    min_latency = np.min(latencies)
    max_latency = np.max(latencies)
    p50_latency = np.percentile(latencies, 50) # 中位数
    p95_latency = np.percentile(latencies, 95) # 95% 的请求都在这个时间内
    p99_latency = np.percentile(latencies, 99) # 极端情况（长尾延迟）
    
    avg_mem = np.mean(memory_usage) if memory_usage else 0
    max_mem = max(memory_usage) if memory_usage else 0
    
    logger.info("\n" + "="*50)
    logger.info("       实时部署 CPU 性能评估 (Batch Size = 1)")
    logger.info("="*50)
    logger.info(f"硬件设备      : {device}")
    logger.info(f"CPU 线程数    : {torch.get_num_threads()}")
    logger.info(f"总请求次数    : {len(latencies)}")
    logger.info("-" * 50)
    logger.info(f"⏱️ 平均延迟 (Avg): {avg_latency:.2f} ms  <-- 核心指标")
    logger.info(f"⏱️ 中位延迟 (P50): {p50_latency:.2f} ms")
    logger.info(f"⏱️ 95% 延迟 (P95): {p95_latency:.2f} ms  <-- 稳定性指标")
    logger.info(f"⏱️ 99% 延迟 (P99): {p99_latency:.2f} ms  <-- 极端卡顿参考")
    logger.info(f"⏱️ 最小/最大延迟 : {min_latency:.2f} / {max_latency:.2f} ms")
    logger.info("-" * 50)
    logger.info(f"💾 内存占用 (Avg): {avg_mem:.2f} MB")
    logger.info(f"💾 内存占用 (Max): {max_mem:.2f} MB")
    logger.info("="*50)
    
    # 简单的评价
    if avg_latency < 50:
        logger.info("✅ 评价: 极快，适合高频实时预测。")
    elif avg_latency < 200:
        logger.info("✅ 评价: 流畅，满足大多数实时业务需求。")
    else:
        logger.info("⚠️ 评价: 较慢，如果业务要求高并发，建议优化模型或增加算力。")

# ---------------------------------------------------------------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------------------------------------------------------------
def main():
    cfg = init_config()
    logger = cfg.logger
    
    # [关键优化] 
    # 对于 Batch=1，多线程往往是累赘。
    # 设为 1 通常延迟最低；设为 2 或 4 可以利用多核加速矩阵乘法，但会增加调度开销。
    # 建议你跑两次：一次 --cpu_threads 1，一次 --cpu_threads 4，看哪个快。
    torch.set_num_threads(cfg.cpu_threads)
    logger.info(f"已设置 CPU 线程数: {cfg.cpu_threads}")
    
    cfg.x_normalizer = load_normalizer(cfg.normalizer['x'])
    cfg.y_normalizer = load_normalizer(cfg.normalizer['y'])
    
    logger.info("正在创建 Dataloaders (强制 Batch Size = 1)...")
    
    # [强制修改] 这里直接传入 batch_size=1
    test_loader = get_test_dataloaders(
        data_config=cfg.data_config, 
        batch_size=1,            # <--- 强制为 1
        x_normalizer=cfg.x_normalizer,
        y_normalizer=cfg.y_normalizer,
        num_workers=0            # 实时模拟不需要多进程加载
    )
    
    device = torch.device("cpu")
    logger.info(f"测试设备: {device}")

    model = build_model(cfg.model_cfg)
    
    checkpoint_path = cfg.eval_model
    try:
        model, _, _, _ = load_checkpoint(checkpoint_path, model, map_location='cpu')
    except:
        model, _, _, _ = load_checkpoint(checkpoint_path, model)
        
    model = model.to(device)
    
    # 开始测试
    run_realtime_benchmark(model, test_loader, device, cfg.test_samples, logger)

if __name__ == '__main__':
    main()