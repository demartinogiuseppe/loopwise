#!/usr/bin/env python
"""Uptrain a loopified LM: distillation from the original model + LM loss.

* n_iters sampled per batch (uniform or log-normal Poisson), truncated BPTT on the last k
  iterations, gradient checkpointing, bf16 via accelerate.
* By default only loop parameters (injection, LoRA, halting head) are trained; add
  ``--train-core`` to also train the shared core layers.

Example (single 24 GB GPU):

    accelerate launch scripts/uptrain.py --model Qwen/Qwen2.5-0.5B \
        --prelude 4 --coda 4 --core-layers 4 --core-init average --max-iters 4 \
        --lora-r 64 --lora-init svd --dataset HuggingFaceFW/fineweb-edu --dataset-config sample-10BT \
        --seq-len 1024 --batch-size 8 --grad-accum 4 --steps 2000 --lr 2e-4 --bf16 --grad-ckpt \
        --bptt-k 2 --output runs/qwen-loop

``--smoke`` runs a few steps on a tiny random model and random tokens (CPU, no download).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopwise import HaltingConfig, LoopConfig, LoopLoraConfig, to_looped  # noqa: E402
from loopwise.training import UptrainConfig, uptrain_step  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--prelude", type=int, default=4)
    p.add_argument("--coda", type=int, default=4)
    p.add_argument("--core-layers", type=int, default=None)
    p.add_argument("--core-init", default="average", choices=["subset", "average", "stepwise", "lower"])
    p.add_argument("--max-iters", type=int, default=4)
    p.add_argument("--min-iters", type=int, default=1)
    p.add_argument("--iters-dist", default="uniform", choices=["uniform", "lognormal_poisson", "fixed"])
    p.add_argument("--injection", default="gated", choices=["none", "add", "linear", "gated"])
    p.add_argument("--cache-strategy", default="per_iteration", choices=["per_iteration", "shared"])
    p.add_argument("--lora-r", type=int, default=0, help="0 disables LoRA")
    p.add_argument("--lora-mode", default="per_iteration", choices=["per_iteration", "shared", "both"])
    p.add_argument("--lora-init", default="svd", choices=["zeros", "svd"])
    p.add_argument("--halting", default="none", choices=["none", "convergence", "kl", "act"])
    p.add_argument("--ponder-weight", type=float, default=0.0)
    p.add_argument("--train-core", action="store_true")
    p.add_argument("--no-share-teacher-weights", dest="share_teacher_weights", action="store_false",
                   help="load the teacher as a second full copy (default: teacher shares the frozen tensors "
                        "of the student, saving one model's worth of RAM and VRAM; ignored with --train-core)")
    p.add_argument("--dataset", default="Salesforce/wikitext")
    p.add_argument("--dataset-config", default="wikitext-103-raw-v1")
    p.add_argument("--text-file", default=None, help="plain text file instead of a HF dataset")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--lm-weight", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--bptt-k", type=int, default=None)
    p.add_argument("--hidden-kd", default="none", choices=["none", "final", "trajectory"],
                   help="also distil the teacher's internal states (final core output or per-iteration trajectory)")
    p.add_argument("--hidden-weight", type=float, default=1.0)
    p.add_argument("--loss-chunk", type=int, default=256,
                   help="compute the LM head and KL/CE loss this many token positions at a time (recomputed in "
                        "backward): same loss and gradients, without the full tokens x vocab fp32 logits in memory "
                        "(GBs with 150k-token vocabularies). 0 = full logits (old behaviour)")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true",
                   help="fp16 frozen weights + fp32 trainable params + loss scaling (GPUs without fast bf16, e.g. Turing)")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--output", default="runs/loop")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-from", default=None,
                   help="warm start: load loop parameters from a directory saved by this script (fresh optimizer/LR)")
    p.add_argument("--skip-batches", type=int, default=0,
                   help="skip this many micro-batches of the data stream first (e.g. data already seen)")
    p.add_argument("--save-every", type=int, default=0, help="write a resumable checkpoint every N steps (0: never)")
    p.add_argument("--resume", action="store_true", help="resume from <output>/ckpt.pt if it exists")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def token_stream(args, tokenizer):
    """Yields fixed-length blocks of token ids, packing documents."""
    if args.smoke:
        g = torch.Generator().manual_seed(args.seed)  # own generator: the stream is reproducible and skippable
        while True:
            yield torch.randint(0, tokenizer, (args.seq_len,), generator=g)
    from datasets import load_dataset

    if args.text_file:
        ds = load_dataset("text", data_files=args.text_file, split="train", streaming=True)
    else:
        ds = load_dataset(args.dataset, args.dataset_config, split="train", streaming=True)
    buf: list[int] = []
    eos = tokenizer.eos_token_id
    for ex in ds:
        text = ex.get("text") or ""
        if not text.strip():
            continue
        buf.extend(tokenizer(text, add_special_tokens=False)["input_ids"] + ([eos] if eos is not None else []))
        while len(buf) >= args.seq_len:
            yield torch.tensor(buf[: args.seq_len])
            buf = buf[args.seq_len:]


def batches(args, tokenizer):
    stream = token_stream(args, tokenizer)
    while True:
        ids = torch.stack([next(stream) for _ in range(args.batch_size)])
        yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def shared_teacher(base):
    """A frozen copy of ``base`` whose parameters and buffers are the *same tensors* (no extra memory).

    Must be called before ``to_looped`` (which changes the decoder stack and config of ``base`` in place).
    Safe because the base weights stay frozen: loopwise builds the core from new tensors (average) or
    wraps the original layers without changing their weights, and only LoRA/injection/halting train.
    With ``--train-core`` the core weights would change, so a separate teacher is loaded instead.
    """
    from transformers import AutoModelForCausalLM

    cfg = copy.deepcopy(base.config)
    with torch.device("meta"):
        teacher = AutoModelForCausalLM.from_config(
            cfg, dtype=next(base.parameters()).dtype,
            attn_implementation=getattr(base.config, "_attn_implementation", None))
    src = dict(base.named_parameters(remove_duplicate=False))
    src_buf = dict(base.named_buffers(remove_duplicate=False))
    for name, mod in teacher.named_modules():
        prefix = name + "." if name else ""
        for k, p in list(mod._parameters.items()):
            if p is not None:
                mod._parameters[k] = torch.nn.Parameter(src[prefix + k].data, requires_grad=False)
        for k, b in list(mod._buffers.items()):
            if b is not None:
                mod._buffers[k] = src_buf[prefix + k]
    leftover = [n for n, t in list(teacher.named_parameters()) + list(teacher.named_buffers()) if t.is_meta]
    if leftover:
        raise RuntimeError(f"shared teacher: tensors not found in the base model: {leftover[:5]}")
    return teacher


def build_models(args, device=None):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    if args.smoke:
        cfg = AutoConfig.for_model("llama", vocab_size=256, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2)
        torch.manual_seed(args.seed)
        teacher = AutoModelForCausalLM.from_config(cfg)
        # own config copy: loopwise edits the student's config in place (num_hidden_layers), which would
        # otherwise also truncate the teacher
        student_base = AutoModelForCausalLM.from_config(copy.deepcopy(cfg))
        student_base.load_state_dict(teacher.state_dict())
        tokenizer = 256
        if args.share_teacher_weights and not args.train_core:
            teacher = None
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        student_base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False)
        if args.share_teacher_weights and not args.train_core:
            teacher = None  # built below from the same tensors: one copy of the weights in RAM and VRAM
        else:
            teacher = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False)
    if teacher is None:
        if device is not None:
            # move first: .to() on the student later would give it new tensors and undo the sharing.
            # Bonus: the LoRA SVD init then runs on the GPU instead of the CPU.
            student_base.to(device)
        teacher = shared_teacher(student_base)
    teacher.eval().requires_grad_(False)
    lcfg = LoopConfig(
        prelude=args.prelude, coda=args.coda, core_layers=args.core_layers, core_init=args.core_init,
        max_iters=args.max_iters, injection=args.injection, cache_strategy=args.cache_strategy,
        bptt_k=args.bptt_k,
        lora=LoopLoraConfig(r=args.lora_r, alpha=2 * args.lora_r, mode=args.lora_mode, init=args.lora_init)
        if args.lora_r > 0 else None,
        halting=HaltingConfig(args.halting) if args.halting != "none" else None,
        base_model_name_or_path=None if args.smoke else args.model,
    )
    student = to_looped(student_base, lcfg)
    student.freeze_base(train_core=args.train_core)
    if args.init_from:
        from safetensors.torch import load_file
        from loopwise.model import ADAPTER_NAME, WEIGHTS_NAME
        path = os.path.join(args.init_from, ADAPTER_NAME)
        sd = load_file(path if os.path.exists(path) else os.path.join(args.init_from, WEIGHTS_NAME))
        own = dict(student.named_parameters())
        dropped = [k for k in sd if ".injection." in k and k not in own]
        if dropped:  # e.g. warm start of an injection="none" run from a gated one
            print(f"warm start: ignoring injection weights not used by --injection {args.injection}: {dropped}")
            sd = {k: v for k, v in sd.items() if k not in dropped}
        _, unexpected = student.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"--init-from: unexpected keys {unexpected[:5]}")
        print(f"warm start: loaded {len(sd)} tensors from {args.init_from}")
    if args.fp16:  # GradScaler cannot unscale fp16 gradients: keep trainable params in fp32
        for p in student.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    if args.grad_ckpt:
        student.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        student.base_model.config.use_cache = False
    return teacher, student, tokenizer


def save_checkpoint(path, raw, opt, sched, acc, step) -> None:
    """Resumable state: trainable params, optimizer, LR schedule, loss scaler, RNG, next step."""
    state = {
        "params": {n: p.detach().cpu() for n, p in raw.named_parameters() if p.requires_grad},
        "opt": opt.state_dict(), "sched": sched.state_dict(),
        "scaler": acc.scaler.state_dict() if acc.scaler is not None else None,
        "step": step,
        "rng": {"torch": torch.get_rng_state(), "py": random.getstate(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic: a crash mid-write keeps the previous checkpoint


def load_checkpoint(path, raw, opt, sched, acc) -> int:
    # weights_only=True: a ckpt.pt is a pickle, and a full unpickle could run code hidden in a file
    # received from someone else. Our checkpoints hold only tensors, numbers, tuples and dicts.
    state = torch.load(path, map_location="cpu", weights_only=True)
    _, unexpected = raw.load_state_dict(state["params"], strict=False)
    if unexpected:
        raise RuntimeError(f"checkpoint: unexpected keys {unexpected[:5]}")
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    if state["scaler"] is not None and acc.scaler is not None:
        acc.scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"]["torch"])
    random.setstate(state["rng"]["py"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state["step"]


def main() -> None:
    args = parse()
    if args.smoke:
        args.prelude, args.coda, args.core_layers = 2, 2, 2
        args.seq_len, args.batch_size, args.steps = min(args.seq_len, 32), 2, min(args.steps, 6)
        args.lora_r = args.lora_r or 4
        args.warmup = 1
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    from accelerate import Accelerator

    acc = Accelerator(mixed_precision="bf16" if args.bf16 else "fp16" if args.fp16 else "no", gradient_accumulation_steps=args.grad_accum)
    teacher, student, tokenizer = build_models(args, device=acc.device)
    student.train()
    if acc.is_main_process:
        student.print_trainable_parameters()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(args.warmup, 1)) * max(0.0, 1 - s / max(args.steps, 1)) ** 0.5)
    student, opt, sched = acc.prepare(student, opt, sched)
    teacher.to(acc.device)
    ucfg = UptrainConfig(min_iters=args.min_iters, max_iters=args.max_iters, iters_distribution=args.iters_dist,
                         kd_weight=args.kd_weight, lm_weight=args.lm_weight, temperature=args.temperature,
                         ponder_weight=args.ponder_weight, hidden_kd=args.hidden_kd,
                         hidden_weight=args.hidden_weight, loss_chunk=args.loss_chunk)
    raw = acc.unwrap_model(student)
    os.makedirs(args.output, exist_ok=True)
    ckpt = os.path.join(args.output, "ckpt.pt")
    start = 0
    if args.resume and os.path.exists(ckpt):
        start = load_checkpoint(ckpt, raw, opt, sched, acc)
        print(f"resumed from {ckpt} at step {start}", flush=True)
    data = batches(args, tokenizer)
    for _ in range(args.skip_batches + start * args.grad_accum):  # continue the stream where it stopped
        next(data)
    log_f = open(os.path.join(args.output, "train_log.jsonl"), "a")
    t0 = time.time()
    for step in range(start, args.steps):
        for _ in range(args.grad_accum):
            batch = {k: v.to(acc.device) for k, v in next(data).items()}
            with acc.accumulate(student):
                loss, logs = uptrain_step(raw, batch, ucfg, teacher=teacher, forward_model=student)
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        if acc.is_main_process and (step % args.log_every == 0 or step == args.steps - 1):
            logs.update(step=step, lr=sched.get_last_lr()[0], elapsed=round(time.time() - t0, 1))
            if torch.cuda.is_available():
                logs["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            print(json.dumps(logs), flush=True)
            log_f.write(json.dumps(logs) + "\n")
            log_f.flush()
        if args.save_every and acc.is_main_process and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
            save_checkpoint(ckpt, raw, opt, sched, acc, step + 1)
    if acc.is_main_process:
        raw.save_pretrained(args.output, adapter_only=not args.train_core and not args.smoke)
        print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
