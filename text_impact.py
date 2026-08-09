"""
text_impact.py - visualize how W4 quantization changes actual GPT-2 text output.

This is a diagnostic script, not a CUDA kernel. It runs the full GPT-2 model in
three modes:

  fp16          original model weights
  w4           weights quantized to 4-bit, then dequantized back for PyTorch
  w4_sparse    W4 plus a small row-wise FP16 residual correction

The goal is to see whether the quantization/residual idea changes real next-token
predictions, before writing or optimizing the CUDA v5 kernel.

Example:

    python text_impact.py --prompt "The future of GPU acceleration is" --budget 4
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from outlier import choose_rowwise_residuals, quantized_and_residual


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def quantize_matrix(W: torch.Tensor, group: int, budget: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (W4_dequant, W4_plus_sparse_residual) for a [N, K] matrix."""
    _, _, _, Wq, residual = quantized_and_residual(W, group)
    per_row = round(W.shape[1] * budget / 100.0)
    idx, val = choose_rowwise_residuals(residual, per_row)
    Wmixed = Wq.float().clone()
    if idx.numel():
        Wmixed.scatter_add_(1, idx.long(), val.float())
    Wmixed = Wmixed.to(torch.float16)
    return Wq.contiguous(), Wmixed.contiguous()


def replace_weight(param: torch.nn.Parameter, value: torch.Tensor) -> None:
    param.data.copy_(value.to(device=param.device, dtype=param.dtype))


def apply_variant(
    model: GPT2LMHeadModel,
    variant: str,
    group: int,
    budget: float,
    quantize_lm_head: bool,
) -> None:
    """Mutate model weights into the selected approximation."""
    if variant == "fp16":
        return

    with torch.no_grad():
        for block in model.transformer.h:
            layers = [
                block.attn.c_attn,
                block.attn.c_proj,
                block.mlp.c_fc,
                block.mlp.c_proj,
            ]
            for layer in layers:
                # GPT-2 Conv1D stores [in, out]; our quantizer expects [out, in].
                W = layer.weight.data.t().contiguous().half()
                Wq, Wmixed = quantize_matrix(W, group, budget)
                chosen = Wq if variant == "w4" else Wmixed
                replace_weight(layer.weight, chosen.t().contiguous())

        if quantize_lm_head:
            # The tied LM head is an ordinary [vocab, hidden] matrix. It is much
            # larger than a GPT-2 block projection, so keep it optional for fast
            # diagnostics.
            W = model.lm_head.weight.data.contiguous().half()
            Wq, Wmixed = quantize_matrix(W, group, budget)
            replace_weight(model.lm_head.weight, Wq if variant == "w4" else Wmixed)


def load_model(variant: str, group: int, budget: float, quantize_lm_head: bool) -> GPT2LMHeadModel:
    model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True).to(DEV).half().eval()
    apply_variant(model, variant, group, budget, quantize_lm_head)
    return model


@torch.no_grad()
def next_token_info(model, tokenizer, prompt: str, topk: int):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEV)
    logits = model(ids).logits[0, -1].float()
    probs = F.softmax(logits, dim=-1)
    top = torch.topk(probs, k=topk)
    return logits, [(tokenizer.decode([idx.item()]), prob.item()) for prob, idx in zip(top.values, top.indices)]


@torch.no_grad()
def greedy_generate(model, tokenizer, prompt: str, tokens: int) -> str:
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEV)
    for _ in range(tokens):
        logits = model(ids).logits[:, -1, :]
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def kl_from_fp16(fp16_logits: torch.Tensor, other_logits: torch.Tensor) -> float:
    p_log = F.log_softmax(fp16_logits, dim=-1)
    q_log = F.log_softmax(other_logits, dim=-1)
    return F.kl_div(q_log, p_log.exp(), reduction="sum").item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The future of GPU acceleration is")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--budget", type=float, default=4.0)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--generate", type=int, default=30)
    ap.add_argument("--quantize-lm-head", action="store_true")
    ap.add_argument("--tokenizer-path", default="hf_gpt2_tokenizer")
    args = ap.parse_args()

    torch.manual_seed(0)
    tokenizer_source = args.tokenizer_path if Path(args.tokenizer_path).exists() else "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_source, local_files_only=True)

    results = {}
    for variant in ("fp16", "w4", "w4_sparse"):
        print(f"loading {variant}...", flush=True)
        model = load_model(variant, args.group, args.budget, args.quantize_lm_head)
        logits, top = next_token_info(model, tokenizer, args.prompt, args.topk)
        text = greedy_generate(model, tokenizer, args.prompt, args.generate)
        results[variant] = {"logits": logits.cpu(), "top": top, "text": text}
        del model
        torch.cuda.empty_cache()

    fp16_logits = results["fp16"]["logits"]
    print("\nPROMPT")
    print(args.prompt)

    print("\nNEXT-TOKEN TOP-K")
    for variant in ("fp16", "w4", "w4_sparse"):
        print(f"\n{variant}")
        if variant != "fp16":
            print(f"  KL from fp16: {kl_from_fp16(fp16_logits, results[variant]['logits']):.4f}")
        for token, prob in results[variant]["top"]:
            shown = token.replace("\n", "\\n")
            print(f"  {shown!r:<18} {prob:.4f}")

    print("\nGREEDY CONTINUATION")
    for variant in ("fp16", "w4", "w4_sparse"):
        print(f"\n--- {variant} ---")
        print(results[variant]["text"])


if __name__ == "__main__":
    main()
