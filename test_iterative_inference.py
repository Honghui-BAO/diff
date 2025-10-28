#!/usr/bin/env python3
"""
测试DIFF_GRM的迭代去噪推理方案
"""

import torch
import numpy as np
from genrec.models.DIFF_GRM.model import DIFF_GRM
from genrec.models.DIFF_GRM.tokenizer import DIFF_GRMTokenizer
from genrec.models.DIFF_GRM.config import load_config

def test_iterative_inference():
    """测试迭代去噪推理"""
    
    # 加载配置
    config = load_config("genrec/models/DIFF_GRM/config.yaml")
    
    # 创建tokenizer（使用随机数据）
    class MockDataset:
        def __init__(self):
            self.n_items = 1000
            self.id2item = {i: f"item_{i}" for i in range(1, 1000)}
    
    dataset = MockDataset()
    tokenizer = DIFF_GRMTokenizer(config, dataset)
    
    # 创建模型
    model = DIFF_GRM(config, tokenizer)
    model.eval()
    
    # 创建测试数据
    batch_size = 2
    seq_len = 10
    n_digit = config['n_digit']
    
    # 模拟历史序列
    history_sid = torch.randint(0, config['codebook_size'], (batch_size, seq_len, n_digit))
    
    # 构建batch
    batch = {
        'history_sid': history_sid,
        'decoder_input_ids': torch.zeros(batch_size, n_digit, dtype=torch.long),
        'decoder_labels': torch.zeros(batch_size, n_digit, dtype=torch.long),
        'labels': torch.zeros(batch_size, n_digit, dtype=torch.long)
    }
    
    print("Testing iterative inference...")
    
    # 测试不同的推理模式
    modes = ["iterative", "iterative_simple", "confidence"]
    
    for mode in modes:
        print(f"\n=== Testing mode: {mode} ===")
        
        try:
            with torch.no_grad():
                # 生成序列
                generated = model.generate(
                    batch=batch,
                    n_return_sequences=3,
                    mode=mode
                )
                
                print(f"Generated shape: {generated.shape}")
                print(f"Generated sequences:")
                for i in range(batch_size):
                    print(f"  Batch {i}: {generated[i, 0].tolist()}")
                
        except Exception as e:
            print(f"Error in mode {mode}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_iterative_inference()
