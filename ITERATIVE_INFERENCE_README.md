# DIFF_GRM 迭代去噪推理方案

## 概述

基于LLADA_REVISED的简单迭代去噪推理方案，提供比复杂beam search更简单、更高效的推理方式。

## 新增推理模式

### 1. `iterative` - 标准迭代去噪
- 每步更新固定数量的codes（由`codes_per_step`控制）
- 基于置信度选择要更新的位置
- 适合大多数场景

### 2. `iterative_simple` - 简化迭代去噪
- 与`iterative`相同，但可能有额外的简化逻辑
- 适合快速验证

## 配置参数

在`config.yaml`中添加了以下配置：

```yaml
# Iterative Denoising Configuration
codes_per_step: 1  # 每步更新的codes数量，None表示基于置信度阈值
confidence_threshold: 0.5  # 置信度阈值（当codes_per_step为None时使用）
```

## 使用方法

### 1. 在代码中调用

```python
# 使用迭代去噪推理
generated_sequences = model.generate(
    batch=batch,
    n_return_sequences=5,
    mode="iterative"  # 或 "iterative_simple"
)
```

### 2. 在训练脚本中

修改`beam_search_modes`配置：

```yaml
beam_search_modes: ["confidence", "random", "iterative", "iterative_simple"]
```

## 算法流程

### 1. 初始化
```python
# 所有位置都是MASK
current_codes = [MASK, MASK, MASK, MASK]
```

### 2. 迭代去噪
```python
for step in range(max_steps):
    # 预测所有位置
    all_logits = model.predict_all_positions(current_codes)
    
    # 计算置信度
    confidence_scores = compute_confidence(all_logits)
    
    # 选择要更新的位置
    positions_to_update = select_positions(confidence_scores)
    
    # 更新选中的位置
    for pos in positions_to_update:
        best_token = all_logits[pos].argmax()
        current_codes[pos] = best_token
    
    # 检查是否完成
    if no_more_masks(current_codes):
        break
```

### 3. 输出
```python
# 返回生成的序列
return generated_sequences  # [B, n_return_sequences, n_digit]
```

## 与Beam Search的对比

| 特性 | Iterative Denoising | Beam Search |
|------|-------------------|-------------|
| **复杂度** | 简单 | 复杂 |
| **计算量** | 低 | 高 |
| **内存使用** | 低 | 高 |
| **推理速度** | 快 | 慢 |
| **质量** | 中等 | 高 |
| **实现难度** | 简单 | 复杂 |

## 优势

1. **简单高效**：比beam search更简单，推理速度更快
2. **内存友好**：不需要维护多个候选序列
3. **易于调试**：逻辑清晰，容易理解和修改
4. **灵活配置**：支持不同的更新策略

## 测试

运行测试脚本：

```bash
cd diff
python test_iterative_inference.py
```

## 注意事项

1. **合法性检查**：生成的序列会通过`codebooks_to_item_id`检查合法性
2. **温度参数**：使用配置中的`temperature`参数控制采样
3. **最大步数**：防止无限循环，最多运行`n_digit * 2`步
4. **随机填充**：如果达到最大步数仍有MASK，会随机填充

## 扩展

可以进一步扩展的功能：

1. **多种选择策略**：除了置信度，还可以使用其他策略
2. **自适应步数**：根据置信度动态调整每步更新的数量
3. **多候选生成**：生成多个不同的候选序列
4. **质量评估**：添加生成质量评估指标
