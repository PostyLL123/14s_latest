#!/bin/bash

# --- SLURM 头部配置 (日志文件) ---
#SBATCH -J train          # 作业名
#SBATCH -o output_%j.log      # 标准输出日志 (%j 代表作业ID)
#SBATCH -e error_%j.log       # 错误信息日志

# --- 1. 准备 Conda 环境 ---
# 注意：在脚本中直接用 conda activate 可能会报错，需要先加载 bashrc
source ~/.bashrc

# 激活你的环境
conda activate torch1

# 打印一下当前 python 路径和 GPU 信息，方便排错
echo "Current Python: $(which python)"
echo "CUDA Info: $(nvidia-smi)"

# --- 2. 运行脚本 ---
# 方案 A：直接用绝对路径运行 (适用于代码里所有文件读取都写死了绝对路径)
python /home/bingxing2/home/scx9kwi/posty/project/14s/train/2-1.train.py

# 方案 B (推荐)：先进入目录再运行 (适用于代码里有 "./data" 这种相对路径)
# 如果你代码里读取数据用了相对路径，请注释掉上面的方案 A，使用下面这两行：
# cd /home/bingxing2/home/scx9kwi/posty/project/14s/train/
# python 2-1.train.py