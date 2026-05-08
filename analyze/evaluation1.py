import pandas as pd
import numpy as np
import os

# ================= 配置 =================
CSV_FILE_PATH = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/transformer_encoder_trans_enc change data/predict/summary_transformer_encoder.csv' 
RATED_POWER = 6000      
RATED_SPEED = 15 
CUT_IN_SPEED = 3.0      
# =======================================

def wind_to_power(v):
    v = np.array(v)
    p = np.zeros_like(v)
    mask_ramp = (v >= CUT_IN_SPEED) & (v < RATED_SPEED)
    p[mask_ramp] = RATED_POWER * ((v[mask_ramp] / RATED_SPEED) ** 3)
    p[v >= RATED_SPEED] = RATED_POWER
    return p

def calculate_fail_rate(y_pred, y_true):
    """计算功率不合格率的辅助函数"""
    p_pred = wind_to_power(y_pred)
    p_true = wind_to_power(y_true)
    
    # 关键区掩码
    mask_critical = (y_true >= 7.0) & (y_true <= 12.0)
    
    power_error_ratio = np.abs(p_pred - p_true) / RATED_POWER
    
    fail_rate_all = np.mean(power_error_ratio > 0.02) * 100
    
    if mask_critical.sum() > 0:
        fail_rate_critical = np.mean(power_error_ratio[mask_critical] > 0.02) * 100
    else:
        fail_rate_critical = 0.0
        
    return fail_rate_all, fail_rate_critical

def evaluate_with_correction(file_path):
    print(f">>> 读取文件: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    if 'sample_id' not in df.columns:
        df['sample_id'] = df.index // 14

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
        y_pred = np.array([x for x in y_pred_list if len(x) == 14])
        y_true = np.array([x for x in y_true_list if len(x) == 14])

    # ================= 1. 原始评估 =================
    rmse_orig = np.sqrt(np.mean((y_pred - y_true)**2))
    fail_all_orig, fail_crit_orig = calculate_fail_rate(y_pred, y_true)

    # ================= 2. 偏差修正 (Bias Correction) =================
    # 计算全局平均偏差 (Bias)
    # 如果 Bias > 0，说明模型倾向于预测偏大；反之偏小
    bias = np.mean(y_pred - y_true)
    
    # 修正预测值：直接平移
    y_pred_corrected = y_pred - bias
    
    # 重新计算指标
    rmse_corr = np.sqrt(np.mean((y_pred_corrected - y_true)**2))
    fail_all_corr, fail_crit_corr = calculate_fail_rate(y_pred_corrected, y_true)

    # ================= 3. 报告输出 =================
    report = (
        f"==========================================================\n"
        f"模型后评估与偏差修正报告 (Post-Evaluation & Correction)\n"
        f"----------------------------------------------------------\n"
        f"诊断结果: \n"
        f"  检测到系统性偏差 (Bias): {bias:.4f} m/s\n"
        f"  (正数表示预测整体偏大，负数表示偏小)\n\n"
        f"对比分析:\n"
        f"----------------------------------------------------------\n"
        f"指标                    | 修正前 (现状) | 修正后 (去除Bias)\n"
        f"----------------------- | ------------- | ----------------\n"
        f"整体 RMSE (m/s)         | {rmse_orig:.4f}        | {rmse_corr:.4f} \n"
        f"总体不合格率 (>2% Pn)   | {fail_all_orig:.2f}%        | {fail_all_corr:.2f}% \n"
        f"关键区不合格率 (7-12m/s)| {fail_crit_orig:.2f}%        | {fail_crit_corr:.2f}% \n"
        f"----------------------------------------------------------\n"
        f"结论:\n"
        f"如果修正后的不合格率大幅下降(例如降到20%以下)，\n"
        f"说明模型能力没问题，建议在工程部署时加上 {bias:.4f} 的固定修正量。\n"
        f"==========================================================\n"
    )
    
    print(report)
    
    with open(file_path.replace('.csv', '_bias_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == '__main__':
    evaluate_with_correction(CSV_FILE_PATH)