import os
import re
import subprocess
import glob

# ==========================================
# ⚙️ Mamba 流水线配置区
# ==========================================
# 1. 你想测试的数据月份/文件夹列表 (带有 -add-feature 后缀)
TEST_FOLDERS = [
    #'DATA-16-20240601-0630-add-feature',
    'DATA-16-20240701-0731-add-feature',
    'DATA-16-20240801-0831-add-feature',
    'DATA-16-20240901-0930-add-feature',
    'DATA-16-20241001-1031-add-feature'
    # 'DATA-16-20240511-0514-add-feature', 
]

# 2. 核心文件与项目路径配置
PROJECT_ROOT = '/home/bingxing2/home/scx9kwi/posty/project/14s_project/14s_V2_trans_enc and mamba_dec'
CONFIG_PATH = os.path.join(PROJECT_ROOT, 'main/configs/test/14s/mamba_decoder.py')

# 调用的脚本绝对路径
PREDICT_SCRIPT = os.path.join(PROJECT_ROOT, 'predict/predict.py')
PLOT_SCRIPT = os.path.join(PROJECT_ROOT, 'analyze/event_plot_compare.py')

# Mamba 模型的 version 名字 (需要传给画图脚本找数据，同时用来检查是否已预测)
MODEL_VERSION = 'mamba_dec change data use_last_steps'

# Mamba 模型预测结果的根输出目录
PREDICT_BASE_DIR = '/home/bingxing2/home/scx9kwi/posty/model_output/14s'


def update_test_folder_in_config(config_path, new_folder):
    """使用正则表达式精准修改 config 文件中的 test_folders"""
    with open(config_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 替换 'test_folders': [...] 里面的内容
    content = re.sub(
        r"('test_folders'\s*:\s*\[).*?(\])", 
        f"\\1\n        '{new_folder}',\n    \\2", 
        content,
        flags=re.DOTALL
    )

    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"🔧 Config 已更新 -> 测试数据切换为: [{new_folder}]")


if __name__ == "__main__":
    print("🚀 开始执行 Mamba 模型批量推理与绘图流水线...")
    
    for folder in TEST_FOLDERS:
        print(f"\n" + "="*60)
        print(f"📂 当前处理数据期间: {folder}")
        print("="*60)
        
        # 💡 核心升级：检查预测结果是否已经存在！
        expected_predict_dir = os.path.join(PREDICT_BASE_DIR, MODEL_VERSION, 'predict', folder)
        existing_summaries = glob.glob(os.path.join(expected_predict_dir, 'summary_*.csv'))
        
        if existing_summaries:
            print(f"✅ 检测到该月预测结果已存在: {existing_summaries[0]}")
            print("⏭️ 跳过深度学习 GPU 推理环节，直接进入画图阶段...")
            
        else:
            # ==========================================
            # 结果不存在，执行标准推理流程
            # ==========================================
            print("🔍 未检测到预测结果，准备启动 GPU 推理...")
            
            # 1. 修改配置文件
            update_test_folder_in_config(CONFIG_PATH, folder)
            
            # 2. 调用 predict.py 执行推理
            cmd = f"python \"{PREDICT_SCRIPT}\" --configs mamba_decoder --project 14s"
            print(f"⏳ 正在执行命令: {cmd}")
            
            # 指定 cwd 为项目根目录，保证 import 路径不出错
            process = subprocess.run(cmd, shell=True, cwd=PROJECT_ROOT)
            if process.returncode != 0:
                print(f"❌ 推理执行失败，跳过该月份。")
                continue
                
            print(f"✅ [{folder}] 推理顺利完成！")
        
        # ==========================================
        # 3. 自动呼叫画图脚本 (不论是新跑的还是跳过的，都会执行画图)
        # ==========================================
        print(f"\n🎨 开始执行极端工况靶向绘图...")
        plot_cmd = f"python \"{PLOT_SCRIPT}\" --folder \"{folder}\" --models \"{MODEL_VERSION}\""
        subprocess.run(plot_cmd, shell=True, cwd=PROJECT_ROOT)
        
    print("\n🎉 Mamba 全流水线任务圆满完成！")