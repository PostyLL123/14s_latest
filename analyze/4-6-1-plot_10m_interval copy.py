import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib.dates as mdates

# ================= 配置区域 =================
# 在这里修改绘图的时间间隔
# 格式示例: '10min', '30min', '1h', '2h'
PLOT_INTERVAL = '10min'  
# ===========================================

# --- 1. 数据加载与预处理 ---
try:
    # 加载数据集
    model_version = 'mamba_dec change data'
    df = pd.read_csv(f'/home/bingxing2/home/scx9kwi/posty/model_output/14s/{model_version}/analyze/reorganized_predictions.csv')
    
    # 将时间列转换为datetime对象并设为索引
    df['time'] = pd.to_datetime(df.iloc[:, 0])
    df = df.set_index('time')
    df = df.drop(df.columns[0], axis=1)

    # --- 2. 动态分组并绘图 ---
    
    # 动态生成目录名，避免不同间隔的文件混在一起
    # 例如: .../visualization/wind_speed_plots_30min_segmented
    output_dir = f'/home/bingxing2/home/scx9kwi/posty/model_output/14s/{model_version}/analyze/visualization/wind_speed_plots_{PLOT_INTERVAL}_segmented'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 使用参数进行分组
    grouper = pd.Grouper(freq=PLOT_INTERVAL)
    
    generated_files = []

    print(f"开始处理，绘图间隔设置为: {PLOT_INTERVAL} ...")

    # 遍历每个时间组
    for group_name, group_df in df.groupby(grouper):
        
        if group_df.empty:
            continue
            
        # 确保组内数据是按时间顺序排列的
        group_df = group_df.sort_index()

        # 初始化列表
        all_true_timestamps, all_true_values = [], []
        all_pred_timestamps, all_pred_values = [], []

        # 遍历组内的每一行
        for index, row in group_df.iterrows():
            # 1. 提取真实值 (t1-t5)
            true_ts = [index + pd.Timedelta(seconds=i) for i in range(1, 6)]
            true_vals = row['true_t1':'true_t5'].values
            
            # 2. 提取预测值 (t1-t5)
            pred_ts = [index + pd.Timedelta(seconds=i) for i in range(1, 6)]
            pred_vals = row['pred_t1':'pred_t5'].values

            # 3. 追加数据
            all_true_timestamps.extend(true_ts)
            all_true_values.extend(true_vals)
            all_pred_timestamps.extend(pred_ts)
            all_pred_values.extend(pred_vals)
            
            # 4. 插入断点 (NaN) 以消除毛刺
            break_time = true_ts[-1] 
            
            # 预测值断开
            #all_pred_timestamps.append(break_time)
            #all_pred_values.append(np.nan)
            
            # 真实值断开 (如果希望真实值连续，注释掉下面两行)
            #all_true_timestamps.append(break_time)
            #all_true_values.append(np.nan)

        if not all_true_timestamps:
            continue

        # --- 开始绘图 ---
        plt.style.use('seaborn-v0_8-whitegrid')
        
        # 根据时间跨度动态调整画布宽度
        # 如果间隔很大（比如1小时），可能需要更宽的画布
        fig_width = 15
        if pd.to_timedelta(PLOT_INTERVAL) > pd.Timedelta('30min'):
            fig_width = 20 
        
        fig, ax = plt.subplots(figsize=(fig_width, 8))

        # 绘制
        ax.plot(all_true_timestamps, all_true_values, label='True Wind Speed', color='black', linewidth=2)
        ax.plot(all_pred_timestamps, all_pred_values, label='Predicted Wind Speed', color='royalblue', linewidth=1.8, alpha=0.9)
        
        # --- 美化图表 ---
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Wind Speed (m/s)', fontsize=12)
        
        # 计算结束时间
        start_time = group_name
        end_time = start_time + pd.to_timedelta(PLOT_INTERVAL)
        
        # 格式化文件名和标题的时间字符串
        start_time_str_file = start_time.strftime('%Y-%m-%d_%H-%M')
        # 如果跨天了，结束时间文件名可能需要带日期，这里简单起见只显示时分
        end_time_str_file = end_time.strftime('%H-%M')
        
        title = f'Segmented Wind Speed Prediction ({start_time.strftime("%Y-%m-%d %H:%M")} to {end_time.strftime("%H:%M")})'
        ax.set_title(title, fontsize=16)
        
        # 设置X轴范围
        ax.set_xlim(start_time, end_time)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
        plt.xticks(rotation=45)
        ax.legend(loc='best')
        plt.tight_layout()
        
        # 保存图表
        filename = f"{output_dir}/wind_speed_{start_time_str_file}_to_{end_time_str_file}.png"
        plt.savefig(filename, dpi=200)
        plt.close(fig)
        generated_files.append(filename)

    print(f"成功生成 {len(generated_files)} 张图表 (间隔: {PLOT_INTERVAL})，已保存至:\n'{output_dir}'")

except FileNotFoundError:
    print("错误：无法找到 'reorganized_predictions.csv' 文件。")
except ValueError as ve:
    print(f"参数配置错误: {ve}")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"处理过程中发生错误: {e}")