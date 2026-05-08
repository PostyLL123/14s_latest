import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler 
import numpy as np
import os
import gc # 引入垃圾回收

class WindSpeedDataset(Dataset):
    """
    内存安全的全量加载数据集 (RAM-Optimized)。
    策略：预分配最终 Tensor，分块读取并立即归一化填充，避免中间变量导致内存峰值。
    """
    def __init__(self, base_dir, folder_list, x_suffix, y_suffix, x_normalizer, y_normalizer, device=None):
        print(f"正在初始化数据集 (内存优化全量加载模式)...")
        
        # -------------------------------------------------------
        # 第一步：只读取文件头，计算总样本数和特征维度
        # -------------------------------------------------------
        self.file_list = [] # 暂存有效的文件路径
        total_samples = 0
        feature_x = 0
        feature_y = 0
        
        print(" -> 扫描文件计算总大小...")
        for folder in folder_list:
            x_path = os.path.join(base_dir, folder, folder + x_suffix)
            y_path = os.path.join(base_dir, folder, folder + y_suffix)
            
            if not os.path.exists(x_path) or not os.path.exists(y_path):
                continue
                
            try:
                # mmap_mode='r' 只读头，不读数据，速度快
                shape_x = np.load(x_path, mmap_mode='r').shape
                shape_y = np.load(y_path, mmap_mode='r').shape
                print(shape_x, shape_y)
                if shape_x[0] != shape_y[0]: continue
                
                total_samples += shape_x[0]
                if feature_x == 0: feature_x = shape_x[1:] # 记录特征维度
                if feature_y == 0: feature_y = shape_y[1:]
                
                self.file_list.append({
                    'x_path': x_path,
                    'y_path': y_path,
                    'count': shape_x[0]
                })
            except Exception:
                continue

        print(f" -> 总样本数: {total_samples}, 准备分配内存...")

        # -------------------------------------------------------
        # 第二步：预分配最终的 PyTorch Tensor
        # 直接申请 float32，避免 float64 的内存浪费
        # -------------------------------------------------------
        # 注意：这里根据你的数据维度可能需要调整 reshape，这里假设数据是 (N, ...)
        self.X = torch.zeros((total_samples, *feature_x), dtype=torch.float32)
        self.Y = torch.zeros((total_samples, *feature_y), dtype=torch.float32)

        # -------------------------------------------------------
        # 第三步：分块读取 -> 归一化 -> 填入 -> 释放
        # -------------------------------------------------------
        current_idx = 0
        print(" -> 开始分块加载数据...")
        
        for file_info in self.file_list:
            count = file_info['count']
            end_idx = current_idx + count
            
            # 1. 读取单文件 (强制转 float32)
            # 使用 allow_pickle=True 以防万一，通常默认即可
            x_chunk = np.load(file_info['x_path']).astype(np.float32)
            y_chunk = np.load(file_info['y_path']).astype(np.float32)
            
            # 2. 立即归一化 (针对这一个小块)
            # 这样避免了对整个几十GB的大数组做归一化产生副本
            if x_normalizer:
                orig_shape = x_chunk.shape
                # 展平处理归一化再变回来 (兼容 scaler 要求)
                if x_chunk.ndim > 2:
                    x_chunk = x_normalizer.transform(x_chunk.reshape(-1, orig_shape[-1])).reshape(orig_shape)
                else:
                    x_chunk = x_normalizer.transform(x_chunk)

            if y_normalizer:
                orig_shape = y_chunk.shape
                if y_chunk.ndim > 2:
                    y_chunk = y_normalizer.transform(y_chunk.reshape(-1, orig_shape[-1])).reshape(orig_shape)
                else:
                    y_chunk = y_normalizer.transform(y_chunk)
            
            # 3. 填入预分配的 Tensor
            # torch.from_numpy 可能会共享内存，但我们要拷贝进 self.X，所以这里是 copy
            self.X[current_idx:end_idx] = torch.from_numpy(x_chunk)
            self.Y[current_idx:end_idx] = torch.from_numpy(y_chunk)
            
            # 4. 更新索引并手动释放内存
            current_idx = end_idx
            
            # 删除临时变量，强制垃圾回收，防止内存堆积
            del x_chunk
            del y_chunk
            # gc.collect() # 可选：如果内存实在紧张可以取消注释，但会稍微拖慢加载速度
            
        print("数据加载完毕。")
        print(f"  输入 X 形状: {self.X.shape}")
        print(f"  显存/内存占用估算: {self.X.element_size() * self.X.numel() / 1024**3:.2f} GB (仅X)")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, index):
        # 此时数据已经在内存里，直接索引，极快
        return self.X[index], self.Y[index]

def get_train_valid_dataloaders(
    data_config,
    batch_size, 
    x_normalizer,
    y_normalizer,
    num_workers=0, 
    pin_memory=True,
    distributed=False 
):
    # 1. 创建训练数据集
    train_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['train_folders'],
        x_suffix=data_config['x_suffix'],
        y_suffix=data_config['y_suffix'],
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
    )
    
    # Sampler 逻辑保持不变
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_shuffle = False
    else:
        train_sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle, 
        # 重要提示：因为数据已经全在内存里，num_workers 不需要太大
        # 设置太大反而会因为多进程复制内存导致开销增加
        num_workers=num_workers, 
        pin_memory=pin_memory,
        sampler=train_sampler
    )
    
    # 2. 创建验证数据集
    val_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['val_folders'],
        x_suffix=data_config['x_suffix'],
        y_suffix=data_config['y_suffix'],
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer
    )
    
    if distributed:
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        val_sampler = None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=val_sampler
    )
    
    print("\nDataloaders 创建成功。")
    return train_loader, val_loader

def get_test_dataloaders(
    data_config,
    batch_size, 
    x_normalizer,
    y_normalizer,
    num_workers=0,
    pin_memory = True
):
    test_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['test_folders'],
        x_suffix=data_config['x_suffix'],
        y_suffix=data_config['y_suffix'],
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    return test_loader


