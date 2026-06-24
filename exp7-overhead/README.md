# Exp7: DeepSeek V3 MoE 单卡 GA 训练 — CPU/GPU Overhead Profiling

## 实验概述

在单张 A800 80GB 上模拟 DeepSeek V3 MoE 单 GPU 工作负载，使用 Nsight Systems profiling 分析梯度累积 (Gradient Accumulation) 训练的 CPU vs GPU 开销。

## 平台

- GPU: 1x NVIDIA A800-SXM4-80GB
- CPU: 2x Intel Xeon Platinum 8374C @ 2.70GHz, 144 logical cores
- 框架: Megatron-Core 0.17.0 (原版) → 0.10.0 (megatron-0.10-adapt) → 0.15.0 (megatron-0.15-adapt)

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

## Megatron-Core 0.15 适配说明 (megatron-0.15-adapt 分支)

### 环境要求

- Megatron-Core == 0.15.0
- PyTorch >= 2.4
- CUDA >= 11.8
- einops, wrapt

### 安装

```bash
# ppc64le / 无预编译 wheel 平台：强制从源码安装，跳过非必要依赖
pip install megatron-core==0.15.0 --no-binary megatron-core --no-deps

# 手动安装实际需要的依赖
pip install einops wrapt

# tokenizers（仅 preproc 脚本需要）
pip install tokenizers
```

> x86_64 平台有预编译 wheel，可直接安装：`pip install megatron-core==0.15.0 --no-deps`

### HAVE_TE bug 已在 0.15 修复

megatron-core 0.10.0 在未安装 TransformerEngine 时存在 `NameError` bug（`gpt_layer_specs.py` 引用未定义的 TE 符号）。0.15 用 `BackendSpecProvider` 抽象层重构了这部分代码，从根本上消除了问题。

**0.15 分支不需要任何补丁**，训练脚本中也不再有 `_ensure_mcore_patched()` 运行时修复代码。`patches/` 目录中的补丁文件仅供 0.10 分支使用。

### 与原版 (0.17.0 / main) 的代码差异

| 项目 | 0.17.0 (main) | 0.15.0 (megatron-0.15-adapt) |
|---|---|---|
| `moe_router_score_function` | `'sigmoid'` | `'sigmoid'`（恢复使用） |
| `moe_router_pre_softmax` | — | `True`（DeepSeek V3 sigmoid 路由配合使用） |
| `get_gpt_layer_local_spec` 函数名 | `get_gpt_layer_local_submodules` | `get_gpt_layer_local_spec`（0.15 函数名） |
| `normalization` 参数 | 传入 `"RMSNorm"` | 传入 `"RMSNorm"`（0.15 重新支持） |
| `TransformerConfig` import | `megatron.core.transformer` | `megatron.core.transformer.transformer_config` |
| HAVE_TE 补丁 | 不需要 | **不需要**（0.15 原生修复） |

### 与 0.10 分支的关键改进

| 改进项 | 0.10.0 | 0.15.0 |
|---|---|---|
| HAVE_TE bug | 需运行时 monkey-patch | 架构级修复 |
| `normalization` in layer spec | 不支持 | 原生支持 |
| `moe_router_score_function` | 不支持 | 原生支持 |
| MoE backend 抽象层 | 无（裸 if/else TE 判断） | `BackendSpecProvider` 统一接口 |

### 验证结果

| 指标 | 0.17.0 (README 值) | 0.10.0 (实测) | 0.15.0 |
|---|---|---|---|
| ga.py Avg step time | 13.154 s | 13.118 s | 待测试 |
| preproc.py Avg step time | 12.530 s | 12.527 s | 待测试 |
| Peak GPU Memory | 71.22 GB | 66.67 GB | 待测试 |
| 参数量 | 2.677B | 2.677B | 2.677B |
