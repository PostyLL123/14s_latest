import re
import json
import numpy as np
import os

def analyze_smoothness(file_path):
    print(f">>> 正在解析文件: {file_path}")
    
    if not os.path.exists(file_path):
        print("错误: 文件不存在。")
        return

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. 提取 JSON 数据
    # 在 HTML 中寻找 const parsedData = [...];
    match = re.search(r'const\s+parsedData\s*=\s*(\[.*?\]);', content, re.DOTALL)
    
    if not match:
        print("错误: 未能在 HTML 中找到 'parsedData' 数据变量。")
        return

    try:
        data = json.loads(match.group(1))
        print(f"成功提取数据样本数: {len(data)}")
    except json.JSONDecodeError as e:
        print(f"JSON 解析失败: {e}")
        return

    # 2. 计算平滑度指标
    # 我们将比较真实值和预测值的一阶差分标准差 (Std of First-order Difference)
    # 如果 Ratio << 1，说明预测值比真实值平滑得多
    
    ratios = []
    valid_samples = 0
    
    print("\n正在分析前 5 个样本的波动性...")
    
    for i, item in enumerate(data):
        # 尝试定位风速序列数据
        # 根据之前的分析，结构可能是 item['metrics']['wind_speed']['true'] / ['pred']
        # 或者 item['metrics']['wind_speed']['true_value'] ... 需尝试
        
        try:
            # 假设结构
            metrics = item.get('metrics', {})
            wind_data = metrics.get('wind_speed', {})
            
            # 尝试获取数组 (兼容常见的键名: true, true_value, real, etc.)
            y_true = None
            y_pred = None
            
            for key in ['true', 'true_value', 'real', 'truth']:
                if key in wind_data:
                    y_true = np.array(wind_data[key])
                    break
            
            for key in ['pred', 'predicted', 'prediction', 'predicted_value']:
                if key in wind_data:
                    y_pred = np.array(wind_data[key])
                    break
            
            if y_true is None or y_pred is None:
                if i == 0: print(f"警告: 样本 {i} 中未找到风速数组，Keys: {wind_data.keys()}")
                continue

            # 计算波动率 (Standard Deviation of Differences)
            # 衡量曲线的“毛刺”程度
            diff_true = np.diff(y_true)
            diff_pred = np.diff(y_pred)
            
            std_diff_true = np.std(diff_true)
            std_diff_pred = np.std(diff_pred)
            
            if std_diff_true > 1e-6:
                ratio = std_diff_pred / std_diff_true
                ratios.append(ratio)
                valid_samples += 1
                
                if i < 5:
                    print(f"样本 {i}: 真值波动={std_diff_true:.4f}, 预测波动={std_diff_pred:.4f}, 比率={ratio:.2f}")

        except Exception as e:
            continue

    # 3. 汇总报告
    if valid_samples > 0:
        avg_ratio = np.mean(ratios)
        print(f"\n{'='*40}")
        print(f"【平滑度分析报告】 (基于 {valid_samples} 个样本)")
        print(f"{'='*40}")
        print(f"平均波动比率 (Pred / True): {avg_ratio:.4f}")
        print(f"----------------------------------------")
        
        if avg_ratio < 0.5:
            print("结论: [严重过平滑]")
            print("预测曲线丢失了大部分高频细节，呈现为平滑的平均线。")
            print("原因: MSE Loss 倾向于输出均值以最小化误差。")
        elif avg_ratio < 0.8:
            print("结论: [轻微过平滑]")
            print("预测曲线比较平滑，丢失了一些极端的突变细节。")
        elif avg_ratio > 1.2:
            print("结论: [甚至比真值更抖]")
            print("模型可能不稳定或出现了震荡。")
        else:
            print("结论: [波动性一致]")
            print("预测曲线的细节丰富度与真实值相当。")
            
    else:
        print("未找到有效数据进行计算。")

if __name__ == "__main__":
    analyze_smoothness("/home/bingxing2/home/scx9kwi/posty/model_output/14s/enhanced_s2s_rmse0.38tf without initial weights custom_loss(1 0.8 1 6.5 3.5) change current_input fix valid bug/analyze/change-ratio&amplitude.html")