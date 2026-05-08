import pandas as pd
import numpy as np
import os

# ================= 配置区域 =================
CSV_FILE_PATH = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/mamba_dec change data use_last_steps/predict/summary_mamba_decoder.csv' 
RATED_POWER = 6000      
RATED_SPEED = 15     
CUT_IN_SPEED = 3.0      
# ===========================================

def wind_to_power(v):
    """将风速转换为功率 (6MW模型)"""
    v = np.array(v)
    p = np.zeros_like(v)
    mask_ramp = (v >= CUT_IN_SPEED) & (v < RATED_SPEED)
    p[mask_ramp] = RATED_POWER * ((v[mask_ramp] / RATED_SPEED) ** 3)
    p[v >= RATED_SPEED] = RATED_POWER
    return p

def calculate_trend_metrics(df):
    """
    计算第一步预测的趋势指标 (方向准确率 & 幅度比例)
    """
    print(">>> 正在计算趋势指标 (需构建历史查找表)...")
    
    # 必须确保有时间列
    if 'base_time' not in df.columns or 'time' not in df.columns:
        print("!!! 错误: CSV缺少 'base_time' 或 'time' 列，无法回溯历史值计算趋势。")
        return 0.0, 0.0, 0

    # 1. 构建全量真实值字典: {time_str: true_value}
    # 这样我们可以通过 base_time 查找到 t0 时刻的真值
    truth_data = df[['time', 'true_value']].drop_duplicates().sort_values('time')
    truth_map = pd.Series(truth_data.true_value.values, index=truth_data.time).to_dict()
    
    total_valid_trends = 0  # 有效的趋势样本数 (排除真实值不变的情况)
    correct_direction_count = 0 # 方向预测正确的数量
    ratio_sum = 0.0 # 幅度比例之和
    
    # 2. 按样本分组，只取第一步 (T1)
    grouped = df.groupby('sample_id')
    
    for _, group in grouped:
        if group.empty: continue
        
        # 获取第一步的数据 (T1)
        row_t1 = group.sort_values('time').iloc[0]
        
        current_time = row_t1['time']
        base_time = row_t1['base_time'] # 这是 T0 时刻
        
        # 查找 T0 时刻的真实值
        if base_time not in truth_map:
            continue # 找不到历史，跳过
            
        val_t0 = truth_map[base_time]
        val_t1_true = row_t1['true_value']
        val_t1_pred = row_t1['predicted_value']
        
        # 计算变率 (Delta)
        delta_true = val_t1_true - val_t0
        delta_pred = val_t1_pred - val_t0
        
        # 过滤掉真实风速几乎没变的情况 (比如 < 0.01m/s)
        # 这种情况下讨论趋势没有意义，且做除法容易溢出
        if abs(delta_true) < 0.01:
            continue
            
        total_valid_trends += 1
        
        # --- A. 判断方向 ---
        # 使用 np.sign 判断符号是否相同
        if np.sign(delta_true) == np.sign(delta_pred):
            correct_direction_count += 1
            
            # --- B. 计算幅度比例 (Ratio) ---
            # 仅在方向正确时计算
            abs_delta_true = abs(delta_true)
            abs_delta_pred = abs(delta_pred)
            
            # 统一公式: 1 - |过冲或欠冲的量| / 真实变化量
            # 如果完美预测，分子为0，Ratio=1
            # 如果预测偏差很大(无论偏大偏小)，Ratio 趋向 0
            diff_magnitude = abs(abs_delta_pred - abs_delta_true)
            ratio = 1.0 - (diff_magnitude / abs_delta_true)
            
            # 截断到 0-1 之间
            ratio = max(0.0, min(1.0, ratio))
            
            ratio_sum += ratio

    # 汇总结果
    acc_direction = (correct_direction_count / total_valid_trends * 100) if total_valid_trends > 0 else 0.0
    avg_ratio = (ratio_sum / correct_direction_count) if correct_direction_count > 0 else 0.0
    
    print(f"    有效趋势样本数: {total_valid_trends}")
    return acc_direction, avg_ratio, total_valid_trends

def evaluate_comprehensive(file_path):
    print(f">>> 读取文件: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    if 'sample_id' not in df.columns:
        df['sample_id'] = df.index // 14

    # =========================================
    # 1. 计算趋势指标 (T1 Trend)
    # =========================================
    trend_acc, trend_ratio, trend_count = calculate_trend_metrics(df)

    # =========================================
    # 2. 计算常规误差指标 (RMSE/MAE/Power)
    # =========================================
    # 数据整理
    grouped = df.groupby('sample_id')
    y_pred_list = []
    y_true_list = []
    
    for _, group in grouped:
        if 'time' in group.columns:
            group = group.sort_values('time')
        y_pred_list.append(group['predicted_value'].values)
        y_true_list.append(group['true_value'].values)
    
    # 过滤非完整样本
    y_pred = np.array([x for x in y_pred_list if len(x) == 14])
    y_true = np.array([x for x in y_true_list if len(x) == 14])
    
    if len(y_pred) == 0:
        print("错误: 没有有效的完整样本(长度14)。")
        return

    # --- 基础误差 ---
    rmse_total = np.sqrt(np.mean((y_pred - y_true)**2))
    mae_total = np.mean(np.abs(y_pred - y_true))
    
    # --- 功率考核 ---
    p_pred = wind_to_power(y_pred)
    p_true = wind_to_power(y_true)
    power_error_ratio = np.abs(p_pred - p_true) / RATED_POWER
    
    # 总体不合格率
    fail_rate_all = np.mean(power_error_ratio > 0.02) * 100
    
    # 关键区掩码
    mask_critical = (y_true >= 7.0) & (y_true <= 12.0)
    
    # 关键区不合格率
    fail_rate_crit = np.mean(power_error_ratio[mask_critical] > 0.02) * 100 if mask_critical.sum() > 0 else 0.0
    
    # [新增] 第1步关键区不合格率
    fail_rate_crit_step1 = 0.0
    if mask_critical[:, 0].sum() > 0:
        fail_rate_crit_step1 = np.mean(power_error_ratio[:, 0][mask_critical[:, 0]] > 0.02) * 100

    # ================= 输出报告 =================
    report = (
        f"==========================================================\n"
        f"   全维度风速预测评估报告 (Comprehensive Evaluation)\n"
        f"==========================================================\n"
        f"1. [趋势拟合能力 - 第一步 T+1]  <-- 核心控制指标\n"
        f"   方向准确率 (Direction Acc)   : {trend_acc:.2f}% \n"
        f"       (说明: 下一秒涨跌是否猜对了?)\n"
        f"   幅度吻合度 (Magnitude Ratio) : {trend_ratio:.4f} / 1.0\n"
        f"       (说明: 0-1分。猜对方向的前提下，变化幅度准不准?)\n"
        f"       (样本基数: {trend_count} 个有效变化点)\n\n"
        f"2. [数值预测精度]\n"
        f"   整体 RMSE (14s)              : {rmse_total:.4f} m/s\n"
        f"   整体 MAE  (14s)              : {mae_total:.4f} m/s\n\n"
        f"3. [一次调频考核模拟 (Power Fail Rate)]\n"
        f"   总体不合格率                 : {fail_rate_all:.2f}%\n"
        f"   关键区不合格率 (14s 平均)    : {fail_rate_crit:.2f}%\n"
        f"   关键区不合格率 (第1步即时)   : {fail_rate_crit_step1:.2f}%\n"
        f"==========================================================\n"
    )
    
    print(report)
    
    with open(file_path.replace('.csv', '_trend_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"报告已保存。")

if __name__ == '__main__':
    evaluate_comprehensive(CSV_FILE_PATH)