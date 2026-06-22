# Exp7: DeepSeek V3 MoE 单卡 GA 训练 — CPU/GPU Overhead Profiling

## 实验概述

在单张 A800 80GB 上模拟 DeepSeek V3 MoE 单 GPU 工作负载，使用 Nsight Systems profiling 分析梯度累积 (Gradient Accumulation) 训练的 CPU vs GPU 开销。

## 平台

- GPU: 1x NVIDIA A800-SXM4-80GB
- CPU: 2x Intel Xeon Platinum 8374C @ 2.70GHz, 144 logical cores
- 框架: Megatron-Core 0.17.0 (PyTorch)

## 模型配置

- 2 层 Transformer, 每层 MoE (4 routed experts + 1 shared expert, top-2 sigmoid routing)
- 参数量: 2.677B (BF16)
- hidden=7168, heads=128, head_dim=56, RoPE, RMSNorm, SiLU/SwiGLU, no bias

## 训练配置

| 参数 | 值 |
|---|---|
| micro_batch_size | 8 |
| accum_steps | 8 |
| effective_batch_size | 64 |
| seq_len | 4096 |
| optimizer | Fused AdamW |
| recompute | None |
| num_steps | 20 |

## 目录结构

```
exp7-overhead/
├── README.md                              # 本文件
├── training/
│   ├── megatron_moe_train_ga.py           # Exp7 训练脚本（随机数据）
│   └── megatron_moe_train_ga_preproc.py   # Exp7+Preproc 训练脚本（真实数据 + BPE 预处理）
└── profiling/
    ├── analyze_exp7.py                    # Profiling 分析脚本（Wall Time / GPU Busy / CPU-GPU Overlap）
    ├── deepseek_moe_ga_exp7.*             # Exp7 profiling 数据 (.nsys-rep + .sqlite)
    └── deepseek_moe_ga_exp7_preproc.*     # Exp7+Preproc profiling 数据 (.nsys-rep + .sqlite)
```

## 运行方式

### 训练 + Profiling 采集

```bash
# Exp7: 随机数据 GA 训练
MKL_NUM_THREADS=18 OMP_NUM_THREADS=18 \
nsys profile -t cuda,nvtx,osrt -s process-tree \
  -o deepseek_moe_ga_exp7 \
  python training/megatron_moe_train_ga.py \
    --micro_batch_size 8 --accum_steps 8 --num_layers 2 --num_steps 20

# Exp7+Preproc: 真实数据 + BPE 预处理 GA 训练
MKL_NUM_THREADS=18 OMP_NUM_THREADS=18 \
nsys profile -t cuda,nvtx,osrt -s process-tree \
  -o deepseek_moe_ga_exp7_preproc \
  python training/megatron_moe_train_ga_preproc.py \
    --micro_batch_size 8 --accum_steps 8 --num_layers 2 --num_steps 20
```

### 导出 SQLite

```bash
nsys export -t sqlite -o deepseek_moe_ga_exp7.sqlite deepseek_moe_ga_exp7.nsys-rep
nsys export -t sqlite -o deepseek_moe_ga_exp7_preproc.sqlite deepseek_moe_ga_exp7_preproc.nsys-rep
```

### 分析

```bash
# 需修改 analyze_exp7.py 中的 DB 路径指向对应 sqlite 文件
python profiling/analyze_exp7.py
```

## 测量方法

### Wall Time

训练脚本中用 `torch.cuda.nvtx.range_push(f"step_{i}")` / `range_pop()` 标记每个 step 边界。
Nsight Systems 在 NVTX_EVENTS 表中记录起止纳秒时间戳，`end - start` 即为该 step 的 wall time。

### GPU Busy Time

从 CUPTI_ACTIVITY_KIND_KERNEL 表查询该 step 范围内所有 GPU kernel 的起止时间，
合并重叠区间后求总长度，即为 GPU 至少有一个 kernel 在执行的时间。

### GPU Utilization

```
GPU Util = GPU Busy Time / Wall Time × 100%
```

## 关键结果

| 指标 | Exp7 (随机数据) | Exp7+Preproc (真实数据) |
|---|---|---|
| Avg Wall Time | 13.154 s/iter | 12.530 s/iter |
| Avg GPU Busy | 13.084 s/iter | 12.420 s/iter |
| GPU Utilization | 99.5% | 99.1% |
| Peak GPU Memory | — | 71.22 GB |

结论：GPU utilization 接近 100%，GPU 是绝对瓶颈；数据预处理完全被 GPU 执行覆盖。

---

## Megatron-Core 0.10 适配说明 (megatron-0.10-adapt 分支)

### 环境要求

- Megatron-Core == 0.10.0
- PyTorch >= 2.4
- CUDA >= 12.0

### 安装

```bash
# 安装 megatron-core（--no-deps 避免拉入不必要的重依赖）
pip install megatron-core==0.10.0 --no-deps

# 安装 tokenizers（仅 preproc 脚本需要）
pip install tokenizers
```

### 必须的 megatron-core 补丁

megatron-core 0.10.0 在未安装 TransformerEngine 时存在 bug：`gpt_layer_specs.py` 中的 `_get_moe_module_spec` 和 `_get_mlp_module_spec` 引用了未定义的 TE 符号（`TEColumnParallelLinear`、`TERowParallelLinear` 等），导致 `NameError`。

修复方式：编辑 `gpt_layer_specs.py`，在所有引用 TE 符号处增加 `HAVE_TE` 守卫条件。

```bash
# 找到文件路径
python -c "import megatron.core.models.gpt.gpt_layer_specs; print(megatron.core.models.gpt.gpt_layer_specs.__file__)"
```

具体修改：

1. **`_get_mlp_module_spec`**（约第 220 行）：`use_te=True` → `use_te=use_te and HAVE_TE`
2. **`_get_moe_module_spec`**（约第 243-253 行）：`use_te and` → `use_te and HAVE_TE and`
3. **shared_experts 子模块**（约第 267 行）：`if use_te else` → `if (use_te and HAVE_TE) else`
4. **dense MLP 子模块**（约第 228 行）：`if use_te else` → `if (use_te and HAVE_TE) else`

### 与原版 (0.17.0) 的代码差异

| 项目 | 0.17.0 (main 分支) | 0.10.0 (megatron-0.10-adapt) |
|---|---|---|
| `max_seqlen_per_dp_cp_rank` | 支持 | 移除（0.10 无此字段） |
| `moe_router_score_function` | `'sigmoid'` | 改用 `moe_router_pre_softmax=True` |
| `get_gpt_layer_local_submodules` | 函数名 | 改为 `get_gpt_layer_local_spec` |
| `normalization` 参数 | 传入 `"RMSNorm"` | 移除（0.10 不支持此参数） |
| `TransformerConfig` import | `megatron.core.transformer` | `megatron.core.transformer.transformer_config` |

### 验证结果

| 指标 | 0.17.0 (README 值) | 0.10.0 (实测) |
|---|---|---|
| ga.py Avg step time | 13.154 s | 13.118 s |
| preproc.py Avg step time | 12.530 s | 12.527 s |
| Peak GPU Memory | 71.22 GB | 66.67 GB |
| 参数量 | 2.677B | 2.677B |
