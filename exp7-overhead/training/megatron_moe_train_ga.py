"""
Exp6: DeepSeek V3 MoE Single-GPU Training with Gradient Accumulation
=====================================================================
micro_bs=4, accum_steps=16, effective_bs=64, seq_len=4096
Config: no recompute, fused AdamW, no empty_cache
"""

import torch
import torch.nn.functional as F
import time
import argparse
import sys
import os

from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def _ensure_mcore_patched():
    """Fix megatron-core 0.10.0 HAVE_TE bug at runtime.

    When TransformerEngine is not installed, gpt_layer_specs references
    undefined TE symbols (TEColumnParallelGroupedLinear etc.), causing
    NameError. This monkey-patches the affected functions to guard all
    TE references with HAVE_TE.
    """
    import megatron.core.models.gpt.gpt_layer_specs as mod

    # Only patch if TE is not installed AND patch hasn't been applied
    if getattr(mod, 'HAVE_TE', True):
        return
    if getattr(mod, '_MCORE_010_PATCHED', False):
        return

    # Original functions (unfixed, from 0.10.0 source)
    # We replace them with HAVE_TE-guarded versions

    def _get_moe_module_spec(
        use_te=True, num_experts=None, moe_grouped_gemm=False, fp8=None,
    ):
        if num_experts is None:
            return None
        _have_te = mod.HAVE_TE
        if use_te and _have_te and moe_grouped_gemm:
            linear_fc1 = mod.TEColumnParallelGroupedLinear
            linear_fc2 = mod.TERowParallelGroupedLinear
        elif use_te and _have_te and fp8:
            linear_fc1 = mod.TEColumnParallelLinear
            linear_fc2 = mod.TERowParallelLinear
        else:
            linear_fc1 = mod.ColumnParallelLinear
            linear_fc2 = mod.RowParallelLinear
        use_te_grouped_gemm = use_te and _have_te and mod.TEColumnParallelGroupedLinear is not None
        return mod.ModuleSpec(
            module=mod.MoELayer,
            submodules=mod.MoESubmodules(
                experts=(
                    mod.MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
                    if not moe_grouped_gemm or use_te_grouped_gemm
                    else None
                ),
                shared_experts=mod.ModuleSpec(
                    module=mod.SharedExpertMLP,
                    params={"gate": False},
                    submodules=mod.MLPSubmodules(
                        linear_fc1=mod.TEColumnParallelLinear if (use_te and _have_te) else mod.ColumnParallelLinear,
                        linear_fc2=mod.TERowParallelLinear if (use_te and _have_te) else mod.RowParallelLinear,
                    ),
                ),
            ),
        )

    def _get_mlp_module_spec(
        use_te=True, num_experts=None, moe_grouped_gemm=False, fp8=None,
    ):
        if num_experts is not None:
            return _get_moe_module_spec(
                use_te=use_te and mod.HAVE_TE,
                num_experts=num_experts,
                moe_grouped_gemm=moe_grouped_gemm,
                fp8=fp8,
            )
        return mod.ModuleSpec(
            module=mod.MLP,
            submodules=mod.MLPSubmodules(
                linear_fc1=mod.TELayerNormColumnParallelLinear if (use_te and mod.HAVE_TE) else mod.ColumnParallelLinear,
                linear_fc2=mod.TERowParallelLinear if (use_te and mod.HAVE_TE) else mod.RowParallelLinear,
            ),
        )

    mod._get_moe_module_spec = _get_moe_module_spec
    mod._get_mlp_module_spec = _get_mlp_module_spec
    mod._MCORE_010_PATCHED = True


_ensure_mcore_patched()


# DeepSeek V3 architecture constants
HIDDEN_SIZE = 7168
NUM_HEADS = 128
NUM_QUERY_GROUPS = 128
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS  # 56
EXPERT_INTERMEDIATE = 2048
SHARED_EXPERT_INTERMEDIATE = 1408
VOCAB_SIZE = 129280


def build_model_config(args):
    config = TransformerConfig(
        num_layers=args.num_layers,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        num_query_groups=NUM_QUERY_GROUPS,
        ffn_hidden_size=EXPERT_INTERMEDIATE,
        bf16=True,
        num_moe_experts=args.num_experts,
        moe_router_topk=args.top_k,
        moe_ffn_hidden_size=EXPERT_INTERMEDIATE,
        moe_shared_expert_intermediate_size=SHARED_EXPERT_INTERMEDIATE,
        moe_router_load_balancing_type='aux_loss',
        moe_aux_loss_coeff=0.0001,
        moe_layer_freq=1,
        moe_router_pre_softmax=True,
        # No recompute
        recompute_granularity=None,
        moe_layer_recompute=False,
        # Single GPU, no parallelism
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        normalization='RMSNorm',
        layernorm_epsilon=1e-6,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    return config


def build_transformer_layer_spec(config):
    submodules = get_gpt_layer_local_spec(
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=False,
        qk_layernorm=False,
        multi_latent_attention=False,
    )
    return submodules


def train_step_ga(model, optimizer, input_ids, labels, step_idx, micro_bs, accum_steps):
    """Training step with gradient accumulation and NVTX markers."""
    torch.cuda.nvtx.range_push(f"step_{step_idx}")

    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0

    for micro_idx in range(accum_steps):
        torch.cuda.nvtx.range_push(f"micro_{micro_idx}")

        # Slice micro-batch: input_ids is (seq_len, effective_bs)
        start_col = micro_idx * micro_bs
        end_col = (micro_idx + 1) * micro_bs
        micro_input = input_ids[:, start_col:end_col].contiguous()
        micro_labels = labels[:, start_col:end_col].contiguous()

        torch.cuda.nvtx.range_push("forward_and_loss")
        loss_tensor = model(
            input_ids=micro_input,
            position_ids=None,
            attention_mask=None,
            labels=micro_labels,
        )
        loss = loss_tensor.mean() if loss_tensor.dim() > 0 else loss_tensor
        # Scale loss for correct gradient accumulation
        loss = loss / accum_steps
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("backward")
        loss.backward()
        torch.cuda.nvtx.range_pop()

        total_loss += loss.item()

        torch.cuda.nvtx.range_pop()  # micro_idx

    torch.cuda.nvtx.range_push("optimizer")
    optimizer.step()
    torch.cuda.nvtx.range_pop()

    torch.cuda.nvtx.range_pop()  # step_idx
    return total_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--accum_steps", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    effective_bs = args.micro_batch_size * args.accum_steps

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend='nccl',
            init_method='tcp://127.0.0.1:29500',
            world_size=1,
            rank=0,
        )

    if not parallel_state.is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
        )
    model_parallel_cuda_manual_seed(args.seed)

    print("=" * 60)
    print("Exp6: Gradient Accumulation Baseline")
    print("DeepSeek V3 Single-GPU Workload Simulation")
    print("=" * 60)
    print(f"Layers: {args.num_layers}, Experts: {args.num_experts}, Top-K: {args.top_k}")
    print(f"Micro BS: {args.micro_batch_size}, Accum Steps: {args.accum_steps}")
    print(f"Effective BS: {effective_bs}, SeqLen: {args.seq_len}")
    print(f"Recomputation: None (disabled)")
    print(f"Optimizer: Fused AdamW")
    print()

    config = build_model_config(args)
    layer_spec = build_transformer_layer_spec(config)

    model = GPTModel(
        config=config,
        transformer_layer_spec=layer_spec,
        vocab_size=VOCAB_SIZE,
        max_sequence_length=args.seq_len,
        pre_process=True,
        post_process=True,
        position_embedding_type='rope',
        rotary_percent=1.0,
    ).cuda().to(torch.bfloat16)
    model.train()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count/1e9:.3f}B")
    print(f"Model size (BF16): {param_count * 2 / 1e9:.3f} GB")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95),
        weight_decay=0.1, fused=True
    )

    mem_after_init = torch.cuda.memory_allocated() / 1e9
    print(f"GPU mem (model+optimizer): {mem_after_init:.2f} GB / 80.00 GB")
    print()

    # Full effective batch: (seq_len, effective_bs)
    input_ids = torch.randint(
        0, VOCAB_SIZE, (args.seq_len, effective_bs), device='cuda'
    )
    labels = torch.randint(
        0, VOCAB_SIZE, (args.seq_len, effective_bs), device='cuda'
    )

    torch.cuda.reset_peak_memory_stats()

    step_times = []
    print(f"Running {args.num_steps} steps (effective_bs={effective_bs}, "
          f"micro_bs={args.micro_batch_size}, accum={args.accum_steps})...")

    for step in range(args.num_steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        try:
            loss = train_step_ga(
                model, optimizer, input_ids, labels, step,
                args.micro_batch_size, args.accum_steps
            )
        except torch.cuda.OutOfMemoryError:
            print(f"\nOOM at step {step}!")
            print(f"Peak memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
            sys.exit(1)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        elapsed = t1 - t0
        step_times.append(elapsed)

        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"  Step {step:3d}: loss={loss:.4f}, time={elapsed:.3f}s, peak={peak:.2f} GB")

    print(f"\n{'='*60}")
    print(f"Results")
    print(f"{'='*60}")
    print(f"Parameters: {param_count/1e6:.1f}M")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB / 80.00 GB")

    warmup = 1
    stable_times = step_times[warmup:warmup+10]
    if stable_times:
        avg = sum(stable_times) / len(stable_times)
        tokens_per_sec = effective_bs * args.seq_len / avg
        print(f"Avg step time (skip warmup, {len(stable_times)} steps): {avg:.3f}s")
        print(f"Throughput: {tokens_per_sec:.0f} tokens/s")


if __name__ == "__main__":
    main()
