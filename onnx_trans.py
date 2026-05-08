import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import os
import psutil
import time
import numpy as np

# ==========================================
# 1. 定义导出专用包装类 (关键步骤)
# ==========================================
class ONNXInferenceWrapper(nn.Module):
    """
    这是一个包装器。
    原因：PyTorch 的 export 默认追踪 forward()。
    但你的 forward() 是用来训练的（需要 teacher forcing）。
    我们需要追踪的是 predict_autoregressive()（推理逻辑）。
    """
    def __init__(self, model, initial_method='trend'):
        super().__init__()
        self.model = model
        self.initial_method = initial_method

    def forward(self, x):
        # 这里的逻辑会被 ONNX "录像"
        # PyTorch 会自动展开(Unroll) for 循环，生成一个包含固定步数的静态图
        return self.model.predict_autoregressive(x, initial_input_method=self.initial_method)

# ==========================================
# 2. 参数统计与资源监控工具 (复用之前的逻辑)
# ==========================================
def count_onnx_params(onnx_path):
    model = onnx.load(onnx_path)
    total_params = 0
    for tensor in model.graph.initializer:
        if len(tensor.dims) > 0:
            total_params += np.prod(tensor.dims)
        else:
            total_params += 1
    return total_params

def benchmark_onnx(onnx_path, input_shape):
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    # 生成虚拟数据
    dummy_input = np.random.rand(*input_shape).astype(np.float32)
    
    process = psutil.Process(os.getpid())
    latencies = []
    
    print("\n--- 开始 ONNX CPU 性能测试 ---")
    # 热身
    for _ in range(5):
        session.run(None, {input_name: dummy_input})
        
    # 测试
    start_cpu = process.cpu_percent(interval=None)
    for _ in range(20):
        t0 = time.time()
        session.run(None, {input_name: dummy_input})
        latencies.append((time.time() - t0) * 1000)
    
    end_cpu = process.cpu_percent(interval=None) # 注意：短时间测试 CPU 统计可能不准
    
    print(f"平均推理耗时: {np.mean(latencies):.2f} ms")
    print(f"P99 推理耗时: {np.percentile(latencies, 99):.2f} ms")
    # 简单的 CPU 估算
    print(f"CPU 瞬时占用变化: {end_cpu}% (仅供参考)")

# ==========================================
# 3. 主执行逻辑
# ==========================================
from utils.checkpoint import save_checkpoint, load_checkpoint
import argparse
import importlib
import sys
from main.model import build_model
def __init__():
    parser = argparse.ArgumentParser(description='S2S Model Prediction')
    parser.add_argument('--configs', type=str, default='enhanced_s2s', help='configs of model')
    parser.add_argument('--local_rank', type=int, default=-1, help='local rank for distributed training (DDP)')
    parser.add_argument('--project', type=str, default='14s', help='project name, e.g., 14s, 60min')
    args = parser.parse_args()
    
    module_name = f'main.configs.test.{args.project}.{args.configs}'
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"!! 错误: 无法加载配置文件: {module_name} !!")
        print(f"   请确保 'main/configs/test/{args.project}/{args.configs}.py' 文件存在。")
        sys.exit(1)
        

    xconfig.local_rank = args.local_rank
    return xconfig


if __name__ == '__main__':
    # 1. 初始化配置和模型
    cfg = __init__()
    # 强制使用 CPU 进行导出，避免设备不一致的麻烦
    cfg.device = torch.device('cpu') 
    
    model = build_model(cfg.model_cfg)
    checkpoint_path = cfg.eval_model
    model, _, _, _ = load_checkpoint(checkpoint_path, model)
    model = model.to('cpu') 
   



    model.eval() # 必须设为 eval 模式

    # 2. 准备包装器和虚拟输入
    # 我们选择 'trend' 模式进行导出，因为这是计算量最大、逻辑最复杂的模式
    wrapper_model = ONNXInferenceWrapper(model, initial_method='trend')
    
    dummy_input = torch.randn(1, cfg.model_cfg.input_len, cfg.model_cfg.n_features) # Batch size = 1

    onnx_filename = "seq2seq_autoregressive.onnx"

    print(f"🚀 开始导出 ONNX 模型: {onnx_filename}")
    print("注意：由于包含 LSTM 循环展开，这可能需要几秒钟...")

    # 3. 执行导出
    torch.onnx.export(
        wrapper_model,                  # 使用包装后的模型
        dummy_input,                    # 虚拟输入
        onnx_filename,
        export_params=True,
        opset_version=13,               # 建议 11 或 13
        do_constant_folding=True,
        input_names=['encoder_input'],  # 这里只有一个输入了，因为 decoder_input 是内部生成的
        output_names=['prediction'],
        dynamic_axes={
            'encoder_input': {0: 'batch_size'},
            'prediction':    {0: 'batch_size'}
        }
    )
    print("✅ 导出完成！")

    # 4. 验证参数量
    pytorch_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    onnx_params = count_onnx_params(onnx_filename)
    
    print("\n📊 参数量对比:")
    print(f"PyTorch 原生参数量: {pytorch_params:,}")
    print(f"ONNX 文件参数量   : {onnx_params:,}")
    
    if abs(pytorch_params - onnx_params) < 10000:
        print(">> 参数量基本一致 (差异通常来自 BatchNorm 融合或常量折叠)。")
    else:
        print(">> 注意：参数量差异较大，请检查是否有层被移除。")

    # 5. 简单的性能基准测试
    benchmark_onnx(onnx_filename, (1, cfg.model_cfg.input_len, cfg.model_cfg.n_features))