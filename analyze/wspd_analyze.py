import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from glob import glob

# 设置绘图风格 (使用支持英文的通用风格)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class WindDataAnalyzer:
    def __init__(self, data_dir, feature_idx=0):
        """
        初始化分析器
        :param data_dir: 存放 .pkl 文件的目录路径
        :param feature_idx: 风速在数据中的列索引 (假设数据是 [T, Features])
        """
        self.data_dir = data_dir
        self.feature_idx = feature_idx
        self.analyze_root = os.path.join(data_dir, 'analyze')
        
        if not os.path.exists(self.analyze_root):
            os.makedirs(self.analyze_root)

    def load_and_process_all(self):
        """遍历目录下所有 .pkl 文件并逐个处理"""
        print(f">>> Scanning directory: {self.data_dir}")
        pkl_files = sorted(glob(os.path.join(self.data_dir, '*.pkl')))
        
        if not pkl_files:
            print("!!! No .pkl files found.")
            return

        global_summary = []

        for pkl_path in pkl_files:
            file_name = os.path.basename(pkl_path)
            file_stem = os.path.splitext(file_name)[0] # 去掉后缀的文件名
            
            # 创建该文件专属的分析目录: data_dir/analyze/文件名/
            sub_dir = os.path.join(self.analyze_root, file_stem)
            if not os.path.exists(sub_dir):
                os.makedirs(sub_dir)
                
            print(f"Processing: {file_name} ...")
            
            try:
                # 1. 加载数据
                values = self._load_single_file(pkl_path)
                if values is None or len(values) == 0:
                    continue
                
                # 2. 计算统计指标
                stats_dict = self._compute_stats(values, file_name)
                global_summary.append(stats_dict)
                
                # 3. 生成独立报告 (TXT)
                self._generate_text_report(stats_dict, sub_dir, file_name)
                
                # 4. 生成图表 (English)
                self._plot_distribution(values, sub_dir, file_name, stats_dict)
                
            except Exception as e:
                print(f"!!! Error processing {file_name}: {e}")
                import traceback
                traceback.print_exc()

        # 5. 生成全局汇总表 (CSV)
        if global_summary:
            df_sum = pd.DataFrame(global_summary)
            # 调整列顺序，把文件名放前面
            cols = ['FileName', 'Count', 'Mean', 'Std', 'Min', 'Max', 'Skewness', 'Kurtosis'] 
            # 加上分布占比列
            dist_cols = [c for c in df_sum.columns if '%' in c]
            cols.extend(dist_cols)
            
            # 确保只选存在的列
            final_cols = [c for c in cols if c in df_sum.columns]
            df_sum = df_sum[final_cols]
            
            sum_path = os.path.join(self.analyze_root, 'global_data_summary.csv')
            df_sum.to_csv(sum_path, index=False)
            print(f"\n>>> All done. Global summary saved to: {sum_path}")

    def _load_single_file(self, pkl_path):
        """读取单个 pickle 文件并提取风速列"""
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        # 格式适配
        if isinstance(data, pd.DataFrame):
            # 假设 feature_idx 对应风速列
            values = data.iloc[:, self.feature_idx].values
        elif isinstance(data, np.ndarray):
            if data.ndim > 1:
                values = data[:, self.feature_idx]
            else:
                values = data
        elif isinstance(data, list):
            values = np.array(data)
            if values.ndim > 1:
                values = values[:, self.feature_idx]
        else:
            print(f"  Warning: Unknown data type {type(data)}")
            return None
            
        # 展平并清洗
        values = values.flatten()
        values = values[~np.isnan(values)]
        return values

    def _compute_stats(self, data, fname):
        """计算核心统计量"""
        # 区间统计
        bins = [0, 3.0, 7.0, 12.0, 25.0, 999.0]
        counts, _ = np.histogram(data, bins)
        total = len(data)
        ratios = counts / total * 100
        
        stats_dict = {
            "FileName": fname,
            "Count": total,
            "Mean": np.mean(data),
            "Variance": np.var(data),
            "Std": np.std(data),
            "Min": np.min(data),
            "Max": np.max(data),
            "Skewness": stats.skew(data),
            "Kurtosis": stats.kurtosis(data),
            
            # 分布占比
            "Ratio <3m/s (Idle)": ratios[0],
            "Ratio 3-7m/s (Start)": ratios[1],
            "Ratio 7-12m/s (Ramp)": ratios[2],
            "Ratio 12-25m/s (Rated)": ratios[3],
            "Ratio >25m/s (Cut-out)": ratios[4]
        }
        return stats_dict

    def _generate_text_report(self, s, out_dir, fname):
        """生成中文分析报告 (保留中文以便您阅读分析建议)"""
        lines = []
        lines.append(f"DATA ANALYSIS REPORT: {fname}")
        lines.append("="*50)
        lines.append(f"样本总数 (Samples): {int(s['Count'])}")
        lines.append("-" * 30)
        lines.append(f"均值 (Mean)      : {s['Mean']:.4f} m/s")
        lines.append(f"标准差 (Std)    : {s['Std']:.4f} m/s")
        lines.append(f"方差 (Variance) : {s['Variance']:.4f}")
        lines.append(f"最小值 (Min)    : {s['Min']:.4f} m/s")
        lines.append(f"最大值 (Max)    : {s['Max']:.4f} m/s")
        lines.append("-" * 30)
        lines.append(f"偏度 (Skewness) : {s['Skewness']:.4f}")
        lines.append(f"峰度 (Kurtosis) : {s['Kurtosis']:.4f}")
        lines.append("-" * 30)
        lines.append("【风速区间分布】")
        lines.append(f"  < 3 m/s (停机/怠速) : {s['Ratio <3m/s (Idle)']:.2f}%")
        lines.append(f"  3 - 7 m/s (起步阶段): {s['Ratio 3-7m/s (Start)']:.2f}%")
        lines.append(f"  7 - 12m/s (关键爬坡): {s['Ratio 7-12m/s (Ramp)']:.2f}%  <-- 重点关注")
        lines.append(f"  12-25 m/s (额定满发): {s['Ratio 12-25m/s (Rated)']:.2f}%")
        lines.append(f"  > 25 m/s  (切出停机): {s['Ratio >25m/s (Cut-out)']:.2f}%")
        lines.append("="*50)
        
        # 智能诊断建议
        lines.append("【数据适用性诊断】")
        
        # 1. 关键区检查
        if s['Ratio 7-12m/s (Ramp)'] < 15.0:
            lines.append("[警告] 关键爬坡区 (7-12m/s) 数据占比过低！")
            lines.append("  -> 建议: 该数据不适合单独作为'验证集'，可能导致无法验证模型在功率剧变区的性能。")
            lines.append("  -> 建议: 如果作为训练集，建议配合 Weighted Loss 增加该区间权重。")
        else:
            lines.append("[合格] 关键爬坡区数据充足，适合训练/测试。")
            
        # 2. 极值检查
        if s['Max'] < 12.0:
            lines.append("[提示] 该数据集缺少满发工况 (>12m/s)。")
            lines.append("  -> 影响: 模型可能学不到额定功率后的平稳特性。")
        
        # 3. 分布形态
        if abs(s['Skewness']) > 1.0:
            lines.append(f"[提示] 数据分布严重偏斜 (Skew={s['Skewness']:.2f})。")
            lines.append("  -> 建议: 检查是否需要进行 Log 变换或更强的归一化处理。")

        with open(os.path.join(out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

    def _plot_distribution(self, data, out_dir, fname, stats_dict):
        """生成英文图表"""
        
        # 1. Histogram & KDE
        plt.figure(figsize=(10, 6))
        sns.histplot(data, bins=50, kde=True, color='royalblue', alpha=0.6, stat='density')
        
        # Add critical zones lines
        plt.axvline(3.0, color='green', linestyle='--', linewidth=1.5, label='Cut-in (3m/s)')
        plt.axvline(11.5, color='red', linestyle='--', linewidth=1.5, label='Rated (11.5m/s)')
        # Highlight ramp zone
        plt.axvspan(7.0, 12.0, color='orange', alpha=0.1, label='Ramp Zone (7-12m/s)')
        
        plt.title(f"Wind Speed Distribution: {fname}", fontsize=14)
        plt.xlabel("Wind Speed (m/s)", fontsize=12)
        plt.ylabel("Density", fontsize=12)
        plt.legend()
        
        # Add stats text box
        textstr = '\n'.join((
            f'Mean: {stats_dict["Mean"]:.2f}',
            f'Std:  {stats_dict["Std"]:.2f}',
            f'Skew: {stats_dict["Skewness"]:.2f}',
            f'Kurt: {stats_dict["Kurtosis"]:.2f}'
        ))
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        plt.gca().text(0.95, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
                       verticalalignment='top', horizontalalignment='right', bbox=props)
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'dist_hist.png'), dpi=150)
        plt.close()

        # 2. Box Plot (Violin)
        plt.figure(figsize=(8, 6))
        sns.violinplot(y=data, color='mediumpurple')
        plt.axhline(11.5, color='red', linestyle=':', label='Rated Speed')
        plt.title(f"Wind Speed Box-Violin Plot: {fname}", fontsize=14)
        plt.ylabel("Wind Speed (m/s)", fontsize=12)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'dist_box.png'), dpi=150)
        plt.close()

# ==========================================
# 执行入口
# ==========================================
if __name__ == "__main__":
    # 请修改这里为您的 pickle 文件所在文件夹路径
    DATA_DIR = '/home/bingxing2/home/scx9kwi/posty/data/14s/16-processed'  
    
    # feature_idx: 如果您的 array 是 (N, 9)，风速在第0列，则设为0
    analyzer = WindDataAnalyzer(data_dir=DATA_DIR, feature_idx=0)
    
    # 开始全量分析
    analyzer.load_and_process_all()
