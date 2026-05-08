#!/bin/bash

# ================= 1. 环境设置 =================
# 加载 conda 配置 (根据你的系统，有时 ~/.bashrc 在脚本模式下不生效，需要手动 source conda.sh)
source ~/.bashrc
# 或者显式加载 conda (如果上面那行没用，把下面这行取消注释并换成你的conda路径)
# source ~/anaconda3/etc/profile.d/conda.sh

# 激活环境
conda activate torch1

# ================= 2. 显卡设置 =================
# 指定使用哪几张卡 (这里是第0张和第1张)
export NUM_GPUS=4

# 告诉 torchrun 启动几个进程 (通常等于上面指定的卡数)


# ================= 3. 脚本路径 =================
SCRIPT_NAME="/home/bingxing2/home/scx9kwi/posty/project/14s_V2_trans_enc/train/2-1.train_multigpu.py"

# ================= 4. 启动命令 =================
echo "------------------------------------------------"
echo "正在启动训练..."
echo "Python路径: $(which python)"
echo "------------------------------------------------"

# 注意：
# 1. --nproc_per_node 必须等于 GPU 数量
# 2. 不需要指定 --master_addr 和 --master_port，torchrun 会自动处理(默认端口29500)
# 3. $SCRIPT_NAME 后面跟的是传给你 Python 脚本的参数



# (如果不想换行写，也可以写成一行：)
torchrun --nproc_per_node=$NUM_GPUS $SCRIPT_NAME 