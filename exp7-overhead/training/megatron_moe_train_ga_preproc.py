"""
Exp7+Preproc: DeepSeek V3 MoE Single-GPU GA Training with Real Data Preprocessing
==================================================================================
micro_bs=8, accum_steps=8, effective_bs=64, seq_len=4096, num_layers=2
Each step: BPE tokenization (CPU) -> H2D transfer -> micro-batch GA training
"""

import torch
import torch.nn.functional as F
import time
import argparse
import sys
import random

from tokenizers import Tokenizer, models, trainers, pre_tokenizers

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

    if getattr(mod, 'HAVE_TE', True):
        return
    if getattr(mod, '_MCORE_010_PATCHED', False):
        return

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
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
EXPERT_INTERMEDIATE = 2048
SHARED_EXPERT_INTERMEDIATE = 1408
VOCAB_SIZE = 129280

# Synthetic text corpus for tokenization
CORPUS_PIECES = [
    "The transformer architecture has fundamentally changed natural language processing. "
    "Self-attention mechanisms allow models to capture long-range dependencies in sequences, "
    "enabling breakthroughs in machine translation, text generation, and question answering. "
    "The scaled dot-product attention computes compatibility between queries and keys, "
    "then uses the resulting weights to produce weighted sums of values.",

    "DeepSeek V3 is a large mixture-of-experts language model with 671 billion parameters. "
    "It employs 256 routed experts per layer with top-8 sigmoid gating, along with one shared "
    "expert. The model uses multi-head latent attention which compresses key-value caches "
    "through low-rank projections, reducing memory requirements during inference.",

    "Training large language models requires careful optimization strategies. AdamW with "
    "weight decay prevents overfitting while learning rate scheduling with warmup stabilizes "
    "early training. Gradient clipping avoids exploding gradients in deep networks. Mixed "
    "precision training using BF16 reduces memory usage and accelerates computation on "
    "modern GPU hardware like the NVIDIA H100 and A800.",

    "Mixture of experts architectures activate only a subset of parameters per token, "
    "enabling massive model capacity without proportional compute cost. The router learns "
    "to dispatch tokens to the most relevant experts. Load balancing losses ensure even "
    "expert utilization during training. Expert parallelism distributes experts across "
    "multiple GPUs to scale beyond single-device memory limits.",

    "Flash attention is an IO-aware exact attention algorithm that minimizes memory "
    "reads and writes to GPU HBM. By tiling the Q, K, V matrices and using online "
    "softmax computation, it achieves near-SRAM-speed attention without materializing "
    "the full attention matrix. This reduces memory complexity from quadratic to linear "
    "in sequence length while maintaining numerical equivalence.",

    "The key innovation in modern LLM training is the combination of tensor parallelism, "
    "pipeline parallelism, and data parallelism. Tensor parallelism splits individual "
    "matrix multiplications across GPUs. Pipeline parallelism assigns different layers "
    "to different devices. Data parallelism replicates the model and partitions the "
    "data batch, with gradient synchronization via all-reduce collective operations.",

    "Reinforcement learning from human feedback aligns language models with human "
    "preferences. The process involves collecting comparison data, training a reward "
    "model, and optimizing the policy using proximal policy optimization. Direct "
    "preference optimization simplifies this by directly learning from preference "
    "pairs without an explicit reward model.",

    "Quantization techniques reduce model precision from floating point to lower "
    "bitwidth representations. INT8 quantization uses calibration data to determine "
    "optimal scaling factors. GPTQ performs layer-wise quantization with Hessian-based "
    "error correction. FP8 training combines E4M3 and E5M2 formats for forward and "
    "backward passes respectively, achieving near-BF16 accuracy with doubled throughput.",

    "Rotary position embeddings encode absolute position through rotation matrices "
    "applied to query and key vectors. This provides relative position information "
    "through dot products of rotated vectors. YaRN extends context length by "
    "dynamically adjusting the rotary base frequency. The interpolation strategy "
    "mixes low-frequency and high-frequency components for smooth extrapolation.",

    "Distributed training communication overhead is dominated by all-reduce operations "
    "for gradient synchronization. Ring all-reduce partitions gradients into chunks "
    "that circulate through a logical ring of GPUs, achieving bandwidth-optimal "
    "communication. Overlapping computation and communication through gradient "
    "bucketing hides latency behind ongoing backward pass computation.",
]

# Expand corpus
random.seed(42)
CORPUS = []
for _ in range(200):
    base = random.choice(CORPUS_PIECES)
    num_sent = random.randint(2, 6)
    sentences = base.split(". ")
    chosen = ". ".join(random.choices(sentences, k=min(num_sent, len(sentences))))
    CORPUS.append(chosen)


def build_tokenizer(vocab_size=32000):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        min_frequency=1,
    )
    tokenizer.train_from_iterator(CORPUS, trainer=trainer)
    tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
    return tokenizer


def preprocess_micro_batch(tokenizer, texts, seq_len, micro_bs):
    """CPU-side BPE tokenization + H2D for one micro-batch."""
    all_input_ids = []
    all_labels = []

    for i in range(micro_bs):
        text = texts[i]
        encoding = tokenizer.encode(text)
        ids = encoding.ids[:seq_len]
        pad_len = seq_len - len(ids)
        if pad_len > 0:
            ids = ids + [0] * pad_len

        input_ids = ids[:-1] + [0]
        labels = ids[1:] + [0]
        all_input_ids.append(input_ids)
        all_labels.append(labels)

    input_ids_cpu = torch.tensor(all_input_ids, dtype=torch.long)
    labels_cpu = torch.tensor(all_labels, dtype=torch.long)
    input_ids_gpu = input_ids_cpu.cuda(non_blocking=True)
    labels_gpu = labels_cpu.cuda(non_blocking=True)
    return input_ids_gpu.t(), labels_gpu.t()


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
        recompute_granularity=None,
        moe_layer_recompute=False,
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


def train_step_ga(model, optimizer, tokenizer, step_idx, micro_bs, accum_steps, seq_len):
    """GA training step with per-micro-batch preprocessing."""
    torch.cuda.nvtx.range_push(f"step_{step_idx}")
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    for micro_idx in range(accum_steps):
        torch.cuda.nvtx.range_push(f"micro_{micro_idx}")

        # Preprocess this micro-batch on CPU
        torch.cuda.nvtx.range_push("preprocess")
        micro_texts = random.sample(CORPUS, micro_bs)
        micro_input, micro_labels = preprocess_micro_batch(
            tokenizer, micro_texts, seq_len, micro_bs
        )
        torch.cuda.current_stream().synchronize()
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("forward_and_loss")
        loss_tensor = model(
            input_ids=micro_input,
            position_ids=None,
            attention_mask=None,
            labels=micro_labels,
        )
        loss = loss_tensor.mean() if loss_tensor.dim() > 0 else loss_tensor
        loss = loss / accum_steps
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("backward")
        loss.backward()
        torch.cuda.nvtx.range_pop()

        total_loss += loss.item()
        del micro_input, micro_labels
        torch.cuda.nvtx.range_pop()

    torch.cuda.nvtx.range_push("optimizer")
    optimizer.step()
    torch.cuda.nvtx.range_pop()

    torch.cuda.nvtx.range_pop()
    return total_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--micro_batch_size", type=int, default=8)
    parser.add_argument("--accum_steps", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    effective_bs = args.micro_batch_size * args.accum_steps

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    random.seed(args.seed)

    print("Building BPE tokenizer from corpus...")
    tokenizer = build_tokenizer(vocab_size=32000)
    print(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}")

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
    print("Exp7+Preproc: GA Training with Real Data Preprocessing")
    print("=" * 60)
    print(f"Layers: {args.num_layers}, Experts: {args.num_experts}, Top-K: {args.top_k}")
    print(f"Micro BS: {args.micro_batch_size}, Accum Steps: {args.accum_steps}")
    print(f"Effective BS: {effective_bs}, SeqLen: {args.seq_len}")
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

    torch.cuda.reset_peak_memory_stats()

    step_times = []
    print(f"Running {args.num_steps} steps (effective_bs={effective_bs}, "
          f"micro_bs={args.micro_batch_size}, accum={args.accum_steps})...")

    for step in range(args.num_steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        try:
            loss = train_step_ga(
                model, optimizer, tokenizer, step,
                args.micro_batch_size, args.accum_steps, args.seq_len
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
    stable_times = step_times[warmup:]
    if stable_times:
        avg = sum(stable_times) / len(stable_times)
        tokens_per_sec = effective_bs * args.seq_len / avg
        print(f"Avg step time (skip warmup, {len(stable_times)} steps): {avg:.3f}s")
        print(f"Throughput: {tokens_per_sec:.0f} tokens/s")


if __name__ == "__main__":
    main()
