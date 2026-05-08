#!/bin/bash

# ================== 1. 路径与参数设置 ==================

source ~/.bashrc

conda activate torch1
# 获取当前脚本所在的绝对目录 (即 .../project/14s/analyze)
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# 获取用户输入的 version 名称
NEW_VERSION="$1"

if [ -z "$NEW_VERSION" ]; then
    echo "错误: 请输入 version 名称！"
    echo "用法示例: ./run_full_process.sh v1.0_test"
    exit 1
fi

# --- 定义文件路径 (使用相对路径，适配你的绝对路径) ---

# 1. Train 配置文件
CONFIG_TRAIN="$SCRIPT_DIR/../main/configs/train/14s/enhanced_s2s.py"

# 2. Test 配置文件 (新增)
# 对应: .../project/14s/main/configs/test/14s/enhanced_s2s.py
CONFIG_TEST="$SCRIPT_DIR/../main/configs/test/14s/enhanced_s2s.py"

# 3. Predict 运行脚本 (新增)
# 对应: .../project/14s/predict/predict.py
PREDICT_SCRIPT="$SCRIPT_DIR/../predict/predict.py"

# 4. Predict 所在的目录 (为了cd进去运行，防止报错)
PREDICT_DIR="$SCRIPT_DIR/../predict"


# ================== 2. 修改配置文件 (Train & Test) ==================

echo "----------------------------------------"
echo ">>> 步骤 1/3: 修改配置文件版本为 '$NEW_VERSION'"

# 修改 Train Config
if [ -f "$CONFIG_TRAIN" ]; then
    sed -i "s/^version = .*/version = '$NEW_VERSION'/" "$CONFIG_TRAIN"
    echo "✔ Train Config 修改完成"
else
    echo "❌ 错误: 找不到 Train 配置文件: $CONFIG_TRAIN"
    exit 1
fi

# 修改 Test Config
if [ -f "$CONFIG_TEST" ]; then
    sed -i "s/^version = .*/version = '$NEW_VERSION'/" "$CONFIG_TEST"
    echo "✔ Test Config  修改完成"
else
    echo "❌ 错误: 找不到 Test 配置文件: $CONFIG_TEST"
    exit 1
fi


# ================== 3. 运行 Predict 生成数据 ==================

echo "----------------------------------------"
echo ">>> 步骤 2/3: 运行 Predict 生成预测数据"

# 为了防止 python 找不到同级模块，我们先进入 predict 目录运行

cd "$PREDICT_DIR"

if [ -f "predict.py" ]; then
    #python predict.py
    
    # 检查 predict 是否成功
    if [ $? -ne 0 ]; then
        echo "❌ Predict 运行失败，脚本终止。"
        exit 1
    fi
    echo "✔ Predict 数据生成完毕。"
else
    echo "❌ 错误: 在 $PREDICT_DIR 下找不到 predict.py"
    exit 1
fi


# ================== 4. 运行 Analyze 系列脚本 ==================

echo "----------------------------------------"
echo ">>> 步骤 3/3: 运行 Analyze 分析脚本"

# 切换回 analyze 目录
cd "$SCRIPT_DIR"

# 定义要运行的 analyze 文件列表 (保持之前的顺序)
#    
FILES=(
    "4-1.analyze.py"
    "4-2.visualize_analyze.py"
    "4-8-1-cal_change_ratio_amplitude.py"
    "4-8-2-visualizaion.py"
)

for PYTHON_FILE in "${FILES[@]}"
do
    if [ -f "$PYTHON_FILE" ]; then
        echo "正在运行: $PYTHON_FILE"
        python "$PYTHON_FILE"
        
        if [ $? -ne 0 ]; then
            echo "❌ $PYTHON_FILE 运行出错，脚本停止。"
            exit 1
        fi
        echo "✔ 完成。"
        echo "------------------"
    else
        echo "⚠️ 跳过: 找不到文件 $PYTHON_FILE"
    fi
done

echo "所有任务 (Config改写 -> Predict -> Analyze) 全部执行完毕！"