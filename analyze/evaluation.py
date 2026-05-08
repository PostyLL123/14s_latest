import pandas as pd
import numpy as np
import os

# ================= 配置 =================
# CSV 文件路径
CSV_FILE_PATH = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/mamba_dec change data use_last_steps/predict/summary_mamba_decoder.csv' 



# 机组参数 (6MW)
RATED_POWER = 6000      # 6000 kW
RATED_SPEED = 15      # 11.5 m/s
CUT_IN_SPEED = 3.0      # 3.0 m/s
# =======================================

def wind_to_power(v):
    """将风速转换为功率 (6MW模型)"""
    v = np.array(v)
    p = np.zeros_like(v)
    mask_ramp = (v >= CUT_IN_SPEED) & (v < RATED_SPEED)
    p[mask_ramp] = RATED_POWER * ((v[mask_ramp] / RATED_SPEED) ** 3)
    p[v >= RATED_SPEED] = RATED_POWER
    return p

def evaluate_long_format_csv(file_path):
    print(f">>> 正在读取文件: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    # 1. 数据清洗与整理
    if 'sample_id' not in df.columns:
        print("警告: 未找到 sample_id 列，假设每 14 行属于一个样本...")
        df['sample_id'] = df.index // 14

    # 提取预测值和真实值
    grouped = df.groupby('sample_id')
    
    y_pred_list = []
    y_true_list = []
    
    for _, group in grouped:
        if 'time' in group.columns:
            group = group.sort_values('time')
        y_pred_list.append(group['predicted_value'].values)
        y_true_list.append(group['true_value'].values)
    
    try:
        y_pred = np.vstack(y_pred_list)
        y_true = np.vstack(y_true_list)
    except ValueError:
        print("错误: 样本长度不一致，尝试过滤非标准长度样本...")
        y_pred = np.array([x for x in y_pred_list if len(x) == 14])
        y_true = np.array([x for x in y_true_list if len(x) == 14])
        
    print(f"成功加载数据: {y_pred.shape[0]} 个样本，序列长度 {y_pred.shape[1]}")

    # ================= 指标计算 =================

    # 1. 全时间步长误差 (Overall)
    rmse_total = np.sqrt(np.mean((y_pred - y_true)**2))
    mae_total = np.mean(np.abs(y_pred - y_true))

    # 2. 前 5 秒误差 (Response Time)
    steps_5s = min(5, y_pred.shape[1])
    rmse_5s = np.sqrt(np.mean((y_pred[:, :steps_5s] - y_true[:, :steps_5s])**2))
    mae_5s = np.mean(np.abs(y_pred[:, :steps_5s] - y_true[:, :steps_5s]))

    # 3. 趋势/平滑性 (Diff Metrics)
    pred_diff = np.diff(y_pred, axis=1)
    true_diff = np.diff(y_true, axis=1)
    
    rmse_diff = np.sqrt(np.mean((pred_diff - true_diff)**2))
    mae_diff = np.mean(np.abs(pred_diff - true_diff))

    # 4. 关键风速区误差 (7-12m/s)
    mask_critical = (y_true >= 7.0) & (y_true <= 12.0)
    if mask_critical.sum() > 0:
        rmse_critical = np.sqrt(np.mean((y_pred[mask_critical] - y_true[mask_critical])**2))
        mae_critical = np.mean(np.abs(y_pred[mask_critical] - y_true[mask_critical]))
    else:
        rmse_critical = 0.0
        mae_critical = 0.0

    # 5. 功率考核 (Fail Rate)
    p_pred = wind_to_power(y_pred)
    p_true = wind_to_power(y_true)
    
    # 计算每个点的功率误差比例 (|P_pred - P_true| / Pn)
    power_error_ratio = np.abs(p_pred - p_true) / RATED_POWER
    
    # --- 总体不合格率 (所有步长) ---
    fail_rate_all = np.mean(power_error_ratio > 0.02) * 100
    
    # --- 关键区不合格率 (所有步长) ---
    if mask_critical.sum() > 0:
        fail_rate_critical = np.mean(power_error_ratio[mask_critical] > 0.02) * 100
    else:
        fail_rate_critical = 0.0

    # --- [新增] 第 1 步 关键区不合格率 (最重要!) ---
    # 提取第 0 列 (第一步)
    ratio_step1 = power_error_ratio[:, 0]
    mask_critical_step1 = mask_critical[:, 0]
    
    if mask_critical_step1.sum() > 0:
        # 只统计第1步且落在关键区的样本
        fail_rate_critical_step1 = np.mean(ratio_step1[mask_critical_step1] > 0.02) * 100
    else:
        fail_rate_critical_step1 = 0.0

    # --- [新增] 前 5 步 关键区不合格率 (响应期) ---
    # 提取前 5 列
    ratio_step5 = power_error_ratio[:, :5]
    mask_critical_step5 = mask_critical[:, :5]
    
    if mask_critical_step5.sum() > 0:
        # 只统计前5步且落在关键区的样本
        fail_rate_critical_step5 = np.mean(ratio_step5[mask_critical_step5] > 0.02) * 100
    else:
        fail_rate_critical_step5 = 0.0

    # ================= 输出与保存 =================
    
    report = (
        f"==========================================================\n"
        f"风速预测模型评估报告 (Source: {os.path.basename(file_path)})\n"
        f"----------------------------------------------------------\n"
        f"1. [整体误差 (All Steps)]\n"
        f"   RMSE : {rmse_total:.4f} m/s\n"
        f"   MAE  : {mae_total:.4f} m/s\n\n"
        f"2. [响应时间考核 (First 5s)]\n"
        f"   RMSE : {rmse_5s:.4f} m/s\n"
        f"   MAE  : {mae_5s:.4f} m/s\n\n"
        f"3. [趋势拟合能力 (Diff Metrics)]\n"
        f"   Diff RMSE : {rmse_diff:.4f} m/s (越低说明形状越准)\n"
        f"   Diff MAE  : {mae_diff:.4f} m/s\n\n"
        f"4. [关键风速区误差 (7-12m/s)]\n"
        f"   RMSE : {rmse_critical:.4f} m/s\n"
        f"   MAE  : {mae_critical:.4f} m/s\n\n"
        f"5. [一次调频功率考核 (Power Fail Rate > 2% Pn)]\n"
        f"   总体不合格率 (14s)     : {fail_rate_all:.2f}%\n"
        f"   关键区不合格率 (14s)   : {fail_rate_critical:.2f}%\n"
        f"   --------------------------------------------\n"
        f"   关键区不合格率 (第1步) : {fail_rate_critical_step1:.2f}%  <-- 核心指标(即刻响应)\n"
        f"   关键区不合格率 (前5步) : {fail_rate_critical_step5:.2f}%  <-- 核心指标(调节过程)\n"
        f"==========================================================\n"
    )
    
    print(report)
    
    output_path = file_path.replace('.csv', '_report.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"报告已保存至: {output_path}")

if __name__ == '__main__':
    evaluate_long_format_csv(CSV_FILE_PATH)