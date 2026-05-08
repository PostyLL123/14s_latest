import os
import pickle
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm

# ================= 配置 =================
# 你的数据目录 (所有pkl文件所在的文件夹)
DATA_DIR = '/home/bingxing2/home/scx9kwi/posty/data/14s/16-processed' 
# 风速在第几列 (假设是第0列)
FEATURE_IDX = 0
# =======================================

def scan_critical_ratio(data_dir):
    print(f">>> 正在扫描目录: {data_dir} ...")
    pkl_files = glob(os.path.join(data_dir, '*.pkl'))
    
    if not pkl_files:
        print("错误: 未找到 .pkl 文件")
        return

    results = []

    for pkl_path in tqdm(pkl_files, desc="Scanning files"):
        file_name = os.path.basename(pkl_path)
        
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            
            # 数据格式兼容处理
            values = None
            if isinstance(data, pd.DataFrame):
                values = data.iloc[:, FEATURE_IDX].values
            elif isinstance(data, np.ndarray):
                if data.ndim > 1:
                    values = data[:, FEATURE_IDX]
                else:
                    values = data
            elif isinstance(data, list):
                values = np.array(data)
                if values.ndim > 1: values = values[:, FEATURE_IDX]
            
            if values is None: continue
            
            # 清洗
            values = values.flatten()
            values = values[~np.isnan(values)]
            
            total_count = len(values)
            if total_count == 0: continue

            # === 核心统计 ===
            # 统计 7 <= v <= 12 的数据量
            crit_count = np.sum((values >= 7.0) & (values <= 12.0))
            crit_ratio = (crit_count / total_count) * 100
            
            # 统计方差 (衡量波动性)
            variance = np.var(values)
            
            results.append({
                'FileName': file_name,
                'Critical_Ratio(%)': round(crit_ratio, 2),
                'Total_Samples': total_count,
                'Variance': round(variance, 2),
                'Mean_Speed': round(np.mean(values), 2),
                'Path': pkl_path
            })
            
        except Exception as e:
            print(f"读取 {file_name} 失败: {e}")

    # === 排序与输出 ===
    # 按 Critical_Ratio 从高到低排序
    df = pd.DataFrame(results)
    df = df.sort_values(by='Critical_Ratio(%)', ascending=False).reset_index(drop=True)
    
    print("\n" + "="*60)
    print("【数据淘金报告】按关键区(7-12m/s)占比排序")
    print("="*60)
    print(df[['FileName', 'Critical_Ratio(%)', 'Mean_Speed', 'Variance']].head(15).to_string())
    print("-" * 60)
    
    # 保存结果
    save_path = os.path.join(data_dir, 'data_quality_ranking.csv')
    df.to_csv(save_path, index=False)
    print(f"完整排名已保存至: {save_path}")
    
    # === 给出建议 ===
    top_files = df.head(5)['FileName'].tolist()
    print(f"\n[建议]: 请优先使用以下文件作为训练集/验证集:")
    print(f"       {top_files}")
    
    avg_ratio = df['Critical_Ratio(%)'].mean()
    print(f"[现状]: 所有文件平均关键区占比为 {avg_ratio:.2f}%")
    if avg_ratio < 15:
        print("[警告]: 整体数据源质量一般，必须挑选头部文件！")

if __name__ == '__main__':
    scan_critical_ratio(DATA_DIR)