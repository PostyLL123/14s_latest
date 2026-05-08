import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyecharts import options as opts
from pyecharts.charts import Line
from typing import List
import argparse
import importlib
from datetime import datetime
# 添加项目根目录到系统路径
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

from utils.analyze_utils import extract_and_group_predictions, merge_prediction_groups

# ==========================================
# 1. 配置加载模块 (保持不变)
# ==========================================
def load_config():
    parser = argparse.ArgumentParser(description='torch_version enhanced s2s model for 14s wind forecast')

    parser.add_argument('--configs', type=str, default='enhanced_s2s', help='configs of model')
    parser.add_argument('--local_rank', type=int, default=0, help='local rank for distributed training') 
    parser.add_argument('--project', type=str, default='14s', help='project name, 14s, 60min or ....')
    args = parser.parse_args()
    
    module_name = 'main.configs.test.' + args.project + '.' + args.configs
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"错误: 无法加载配置文件: {module_name}")
        sys.exit(1)
        
    return xconfig

# ==========================================
# 2. 功率转换工具函数
# ==========================================
def wind_to_power_calc(v, Pn, v_cutin=3.0, v_rated=11.5):
    v = np.array(v)
    p = np.zeros_like(v)
    mask_ramp = (v >= v_cutin) & (v < v_rated)
    p[mask_ramp] = Pn * ((v[mask_ramp] / v_rated) ** 3)
    p[v >= v_rated] = Pn
    return p

# ==========================================
# 3. 核心评测逻辑 (含保存功能)
# ==========================================
def evaluate_results(cfg, rated_power=6000, rated_speed=11.5, cut_in=3.0):
    
    analyze_dir = os.path.join(cfg.work_dir, 'analyze')
    csv_path = os.path.join(analyze_dir, 'reorganized_predictions.csv')
    
    print(f"\n>>> 开始评估模型")
    print(f"    配置文件: {cfg.model_cfg.model_name if hasattr(cfg, 'model_cfg') else 'Unknown'}")
    
    if not os.path.exists(csv_path):
        print(f"!!! 错误: 文件不存在: {csv_path}")
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"!!! 读取 CSV 失败: {e}")
        return

    pred_cols = sorted([c for c in df.columns if 'pred' in c.lower()])
    true_cols = sorted([c for c in df.columns if 'true' in c.lower() or 'real' in c.lower()])
    
    if not pred_cols:
        print("!!! 错误: CSV中未找到 pred 或 true 列")
        return

    y_pred = df[pred_cols].values
    y_true = df[true_cols].values

    # --- 指标计算 ---
    # 1. 风速
    mse_total = np.mean((y_pred - y_true)**2)
    rmse_total = np.sqrt(mse_total)
    mae_total = np.mean(np.abs(y_pred - y_true))

    # 2. 5秒响应
    steps_5s = min(5, y_pred.shape[1])
    rmse_5s = np.sqrt(np.mean((y_pred[:, :steps_5s] - y_true[:, :steps_5s])**2))

    # 3. 趋势 Diff
    pred_diff = np.diff(y_pred, axis=1)
    true_diff = np.diff(y_true, axis=1)
    rmse_diff = np.sqrt(np.mean((pred_diff - true_diff)**2))
    mae_diff = np.mean(np.abs(pred_diff - true_diff))

    # 4. 功率考核
    p_pred = wind_to_power_calc(y_pred, Pn=rated_power, v_cutin=cut_in, v_rated=rated_speed)
    p_true = wind_to_power_calc(y_true, Pn=rated_power, v_cutin=cut_in, v_rated=rated_speed)
    power_error_ratio = np.abs(p_pred - p_true) / rated_power
    fail_rate = np.mean(power_error_ratio > 0.02) * 100
    
    mask_critical = (y_true >= 7.0) & (y_true <= 12.0)
    fail_rate_critical = np.mean(power_error_ratio[mask_critical] > 0.02) * 100 if mask_critical.sum() > 0 else 0.0

    # ================= 打印并构建报告内容 =================
    report_lines = []
    report_lines.append("="*50)
    report_lines.append(f"   风速预测模型评估报告 (Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    report_lines.append(f"   机组参数: {rated_power/1000}MW | 额定风速 {rated_speed}m/s")
    report_lines.append("="*50)
    report_lines.append(f"1. 整体风速精度 (14s):")
    report_lines.append(f"   RMSE: {rmse_total:.4f} m/s")
    report_lines.append(f"   MAE : {mae_total:.4f} m/s")
    report_lines.append(f"\n2. 5秒响应能力 (前5s):")
    report_lines.append(f"   RMSE (5s): {rmse_5s:.4f} m/s")
    report_lines.append(f"\n3. 趋势拟合 (Diff):")
    report_lines.append(f"   Diff RMSE: {rmse_diff:.4f} m/s")
    report_lines.append(f"   Diff MAE : {mae_diff:.4f} m/s")
    report_lines.append(f"\n4. 一次调频考核模拟 (阈值 ±2% Pn):")
    report_lines.append(f"   总体不合格率: {fail_rate:.2f}%")
    report_lines.append(f"   关键区(7-12m/s)不合格率: {fail_rate_critical:.2f}%")
    report_lines.append("="*50 + "\n")

    # 打印到控制台
    for line in report_lines:
        print(line)

    # ================= 保存文件逻辑 =================
    
    # 1. 保存详细 TXT 报告 (覆盖写，保证是最新一次的)
    report_path = os.path.join(analyze_dir, 'evaluation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    print(f"✅ 详细报告已保存: {report_path}")

    # 2. 保存/追加 CSV 汇总记录 (用于对比多次实验)
    summary_csv_path = os.path.join(analyze_dir, 'evaluation_summary.csv')
    
    # 准备当前实验的数据行
    record = {
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'RMSE_Total': round(rmse_total, 4),
        'MAE_Total': round(mae_total, 4),
        'RMSE_5s': round(rmse_5s, 4),
        'Diff_RMSE': round(rmse_diff, 4),
        'Fail_Rate_Overall(%)': round(fail_rate, 2),
        'Fail_Rate_Critical(%)': round(fail_rate_critical, 2),
        'Rated_Power': rated_power
    }
    
    new_df = pd.DataFrame([record])

    if os.path.exists(summary_csv_path):
        # 如果文件存在，追加模式 (不写表头)
        new_df.to_csv(summary_csv_path, mode='a', header=False, index=False)
    else:
        # 如果文件不存在，新建模式 (写表头)
        new_df.to_csv(summary_csv_path, mode='w', header=True, index=False)
        
    print(f"✅ 历史记录已追加: {summary_csv_path}")

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == '__main__':
    cfg = load_config()
    evaluate_results(cfg, rated_power=6000, rated_speed=11.5)