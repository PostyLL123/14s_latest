import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ==============================================================================
# ⚙️ 全局配置区
# ==============================================================================
# 解决画图中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 1Hz 物理分析数据的基础路径
DATA_BASE_DIR = '/home/bingxing2/home/scx9kwi/posty/data/14s/16-unzip'

# 2. Mamba 模型预测结果的基础路径
PREDICT_BASE_DIR = '/home/bingxing2/home/scx9kwi/posty/model_output/14s'

# 3. 关注的异常事件
EVENT_TYPES = ['风速下降异常标志位', '风速上升异常标志位']

# 画图时的前后缓冲时间 (秒)
BUFFER_SEC = 60 

# 💡 核心配置：轨迹抽样步长 (Stride)
# 如果是 1s 滑动窗口，每秒画一条 14s 的线会导致图上重叠 14 条线，可能太密集。
# 设置为 1：画出所有的预测轨迹（最详细，但可能有点乱）
# 设置为 2 或 3：每隔 2~3 秒抽样画一条轨迹（视觉上更清爽，容易看清走向）
PLOT_STRIDE = 1

# 为不同模型预设对比颜色
COLOR_PALETTE = ['red', 'blue', 'green', 'purple', 'orange']

# ==============================================================================
# 🛠️ 核心功能函数
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='绘制多模型在极端事件下的轨迹图')
    parser.add_argument('--folder', type=str, required=True, help='预测数据所在文件夹')
    parser.add_argument('--models', type=str, required=True, help='逗号分隔的模型version列表')
    return parser.parse_args()

def load_raw_predictions(version_name, folder_name):
    """读取模型的 summary.csv，保留最原始的 base_time 和 time 结构"""
    predict_dir = os.path.join(PREDICT_BASE_DIR, version_name, 'predict', folder_name)
    csv_files = glob.glob(os.path.join(predict_dir, 'summary_*.csv'))
    
    if not csv_files:
        print(f"⚠️ 找不到模型预测结果: {predict_dir}")
        return None
        
    print(f"📄 正在加载原始预测轨迹: {csv_files[0]}")
    df = pd.read_csv(csv_files[0], parse_dates=['time', 'base_time'])
    
    # 按照发出预测的时间 (base_time) 和 预测的未来时间 (time) 排序
    df = df.sort_values(['base_time', 'time'])
    return df

def plot_events(folder_name_with_suffix, model_versions):
    # ---------------------------------------------------------
    # 1. 加载 1Hz 真实物理数据 (背景真相)
    # ---------------------------------------------------------
    base_folder_name = folder_name_with_suffix.replace('-add-feature', '')
    pkl_path = os.path.join(DATA_BASE_DIR, base_folder_name, base_folder_name, '1hz_complex_wind_analyzed.pkl')
    if not os.path.exists(pkl_path):
        pkl_path = os.path.join(DATA_BASE_DIR, base_folder_name, '1hz_complex_wind_analyzed.pkl')
    
    if not os.path.exists(pkl_path):
        print(f"❌ 找不到 1Hz 背景数据: {pkl_path}")
        return

    print(f"\n📥 正在加载 1Hz 物理分析数据: {pkl_path}")
    plc_df = pd.read_pickle(pkl_path)
    
    # ---------------------------------------------------------
    # 2. 加载所有需要对比的模型预测数据
    # ---------------------------------------------------------
    preds_dict = {}
    for i, version in enumerate(model_versions):
        raw_df = load_raw_predictions(version, folder_name_with_suffix)
        if raw_df is not None:
            preds_dict[version] = {
                'data': raw_df,
                'color': COLOR_PALETTE[i % len(COLOR_PALETTE)]
            }

    if not preds_dict:
        return

    # ---------------------------------------------------------
    # 3. 扫描并绘制异常事件轨迹图
    # ---------------------------------------------------------
    for event in EVENT_TYPES:
        if event not in plc_df.columns:
            continue
            
        is_event = plc_df[event].astype(int)
        diff = is_event.diff().fillna(0)
        starts = plc_df.index[diff == 1].tolist()
        ends = plc_df.index[diff == -1].tolist()
        
        if not starts:
            continue
            
        print(f"\n🎯 发现 {len(starts)} 次 [{event}]，开始绘制意大利面条图(轨迹图)...")
        
        # 建立输出文件夹 (专门建一个 Trajectory 文件夹)
        primary_model = model_versions[0]
        event_out_dir = Path(PREDICT_BASE_DIR) / primary_model / 'predict' / folder_name_with_suffix / 'event' / 'Trajectory' / event
        os.makedirs(event_out_dir, exist_ok=True)
        
        for i in range(len(starts)):
            ev_start = starts[i]
            ev_end = ends[i] if i < len(ends) else plc_df.index[-1]
            
            plot_start = ev_start - pd.Timedelta(seconds=BUFFER_SEC)
            plot_end = ev_end + pd.Timedelta(seconds=BUFFER_SEC)
            
            bg_df = plc_df.loc[plot_start:plot_end]
            if bg_df.empty: continue
            
            plt.figure(figsize=(15, 7))
            
            # --- 绘制黑色的真实风速线 (加粗，垫在最底下) ---
            v_wind_col = '.st_WindSpdOut.Glv.WindSpd.r3sAvg' 
            plt.plot(bg_df.index, bg_df[v_wind_col], color='black', linewidth=3.5, label='True Wind Speed (1Hz)', zorder=1)
            
            # --- 核心：批量绘制断开的预测轨迹 ---
            for v_name, m_info in preds_dict.items():
                m_df = m_info['data']
                
                # 过滤出这段时间内的所有预测事件
                mask = (m_df['base_time'] >= plot_start) & (m_df['base_time'] <= plot_end)
                event_m_df = m_df[mask].copy()
                
                if event_m_df.empty: continue
                
                # 根据配置的步长进行抽样，防止图太糊
                valid_bases = event_m_df['base_time'].unique()[::PLOT_STRIDE]
                event_m_df = event_m_df[event_m_df['base_time'].isin(valid_bases)]
                
                # 🔪 绝技：构建插入 NaN 的序列，使得画笔在同一组 prediction 结束后“抬起”
                x_vals, y_vals = [], []
                for base, group in event_m_df.groupby('base_time'):
                    x_vals.extend(group['time'].tolist())
                    x_vals.append(group['time'].iloc[-1]) # 追加一个相同的时间X，但是Y给空值
                    
                    y_vals.extend(group['predicted_value'].tolist())
                    y_vals.append(np.nan)                 # 画笔在这里抬起断开
                
                short_name = v_name[:25] + "..." if len(v_name) > 25 else v_name
                
                # 画出该模型所有的 14s 轨迹 (全部用实线，加入一定的透明度)
                plt.plot(x_vals, y_vals, color=m_info['color'], linestyle='-', 
                         linewidth=1.5, alpha=0.6, label=f'Pred Trajectories: {short_name}', zorder=2)
            
            # --- 高亮标志位触发的时间段 ---
            plt.axvspan(ev_start, ev_end, color='red', alpha=0.15, label=f'{event} Trigger Zone', zorder=0)
            
            # 装饰图表
            plt.title(f'14s Trajectories Comparison @ {ev_start.strftime("%Y-%m-%d %H:%M:%S")}', fontsize=16, fontweight='bold')
            plt.ylabel('Wind Speed (m/s)', fontsize=13)
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.legend(loc='upper right', ncol=2)
            
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            plt.xticks(rotation=0)
            
            # 存图
            filename = f"Trajectory_{i+1:03d}_{ev_start.strftime('%d_%H%M%S')}.png"
            plt.savefig(event_out_dir / filename, dpi=200, bbox_inches='tight')
            plt.close()
            
        print(f"✅ 轨迹图已全部保存至: \n   -> {event_out_dir}")

if __name__ == "__main__":
    args = parse_args()
    models_list = [m.strip() for m in args.models.split(',')]
    plot_events(args.folder, models_list)