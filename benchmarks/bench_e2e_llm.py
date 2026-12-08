"""End-to-end LLM benchmarks: perplexity, needle-in-a-haystack, decode speed, prefill memory.

Baseline ("fp16") = the same model with an exact bf16/fp16 DynamicCache + SDPA attention, driven
through the *same* chunked-prefill / token-by-token loops, so differences isolate the KV cache.

    python benchmarks/bench_e2e_llm.py ppl     --ctx 8192 32768 --bits 6 4
    python benchmarks/bench_e2e_llm.py niah    --ctx 8192 16384 32768 --depths 0 0.25 0.5 0.75 1
    python benchmarks/bench_e2e_llm.py speed   --ctx 4096 32768 131072
    python benchmarks/bench_e2e_llm.py prefill --ctx 65536
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from adabitflash.integrations.torch_op import ATTN_NAME, AdaBitFlashHFCache, register

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load(name, max_ctx):
    register()
    tok = AutoTokenizer.from_pretrained(name)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    if max_ctx > 32768:  # Qwen2.5 long-context recipe: YaRN x4 (128K)
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        theta = rp.get("rope_theta", getattr(cfg, "rope_theta", 1e6))
        cfg.rope_parameters = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
                               "rope_theta": theta}
        cfg.max_position_embeddings = 131072
    big = ARGS is not None and ARGS.wbits and ARGS.cpu_load
    model = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16)
    if not big:
        model = model.cuda()
    model.eval()
    if ARGS is not None and ARGS.wbits:
        from adabitflash.integrations.bitplane_linear import quantize_model
        st = quantize_model(model, bits=ARGS.wbits, placement=ARGS.wplacement, lm_head_bits=ARGS.lm_head_bits or None)
        print(json.dumps({"weight_bits": ARGS.wbits, "lm_head_bits": ARGS.lm_head_bits, "placement": ARGS.wplacement,
                          **st}), flush=True)
    if big:
        # Model larger than VRAM in bf16: Linear layers are bit-plane on the GPU now; the token
        # embedding table stays in host RAM (row lookups), everything else moves to the GPU.
        model.model.embed_tokens = CpuEmbedding(model.model.embed_tokens)
        model.to("cuda")
        torch.cuda.empty_cache()
        print(json.dumps({"gpu_resident_MB": round(torch.cuda.memory_allocated() / 2**20)}), flush=True)
    return tok, model


class CpuEmbedding(torch.nn.Module):
    """Embedding lookup in host RAM; the table is a plain attribute so .to("cuda") leaves it."""

    def __init__(self, emb):
        super().__init__()
        self._w = emb.weight.detach().cpu()
        self.embedding_dim = self._w.shape[1]
        self.num_embeddings = self._w.shape[0]

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.cpu(), self._w).to(ids.device, non_blocking=True)


def wikitext_ids(tok, n_tokens, split="test"):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1" if split == "test" else "wikitext-103-raw-v1",
                      split=split if split == "test" else "train[:5%]")
    text = "".join(ds["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    assert ids.numel() >= n_tokens, f"corpus has only {ids.numel()} tokens"
    return ids


ARGS = None
EXACT: dict = {}   # bits -> exact layer list (filled by setup_exact)


def setup_exact(a, model, tok):
    """Resolves --exact: explicit layer ids, 'auto' (calibrated per bit-width) or 'none'."""
    from adabitflash.integrations.torch_op import calibrate_exact_layers, calibrate_precision
    for b in a.bits:
        if b == "auto":
            ids = wikitext_ids(tok, 4096, split="train")[:2048][None].cuda()
            ex, lb, _ = calibrate_precision(model, ids, a.calib_threshold, a.calib_threshold_auto4)
            EXACT["auto"] = (ex, lb)
            print(json.dumps({"bits": "auto", "exact_layers": ex, "layer_bits": lb,
                              "avg_bits_non_exact": sum(b for i, b in enumerate(lb) if i not in ex) /
                              max(1, len(lb) - len(ex))}), flush=True)
            continue
        if a.exact == ["none"]:
            EXACT[str(b)] = []
        elif a.exact == ["auto"]:
            ids = wikitext_ids(tok, 4096, split="train")[:2048][None].cuda()
            thr = a.calib_threshold if int(b) == 6 else a.calib_threshold_4bit
            EXACT[str(b)] = calibrate_exact_layers(model, ids, bits=int(b), threshold=thr)[0]
        else:
            EXACT[str(b)] = [int(x) for x in a.exact]
        print(json.dumps({"bits": b, "exact_layers": EXACT[str(b)]}), flush=True)


def make_cache(model, kind, max_seq, bits=6, **kw):
    if kind == "fp16":
        model.set_attn_implementation("sdpa")
        return DynamicCache(config=model.config)
    model.set_attn_implementation(ATTN_NAME)
    kw.setdefault("vram_headroom_mb", ARGS.headroom_mb)
    kw.setdefault("dense", ARGS.dense)
    kw.setdefault("tail_pages", ARGS.tail_pages)
    kw.setdefault("prefetch_next_layer", ARGS.prefetch)
    if bits == "auto":
        ex, lb = EXACT["auto"]
        return AdaBitFlashHFCache.from_model(model, max_seq=max_seq, bits=6, layer_bits=lb, exact_layers=ex, **kw)
    kw.setdefault("exact_layers", EXACT.get(str(bits), []))
    layer_bits = None
    if bits == "adaptive":
        from adabitflash.cache import CacheConfig
        layer_bits, bits = CacheConfig.adaptive_bits(model.config.num_hidden_layers), 6
    return AdaBitFlashHFCache.from_model(model, max_seq=max_seq, bits=bits, layer_bits=layer_bits, **kw)


def close(cache):
    if isinstance(cache, AdaBitFlashHFCache):
        cache.close()


def _bits(kind):
    return kind[3:] if kind[3:] in ("auto", "adaptive") else int(kind[3:])


@torch.no_grad()
def chunked_prefill(model, ids, cache, chunk, want_logits=False):
    """Feeds ids [N] in chunks; returns summed NLL of next-token predictions (if want_logits)."""
    nll, cnt = 0.0, 0
    for s in range(0, ids.numel(), chunk):
        x = ids[s:s + chunk][None].cuda()
        if want_logits:
            logits = model(input_ids=x, past_key_values=cache, use_cache=True).logits[0].float()
            tgt = ids[s + 1:s + 1 + x.shape[1]].cuda()
            lp = torch.log_softmax(logits[:tgt.numel()], -1)
            nll -= lp.gather(1, tgt[:, None]).sum().item()
            cnt += tgt.numel()
            del logits, lp
        else:
            out = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return (nll, cnt) if want_logits else out.logits[0, -1]


@torch.no_grad()
def decode_nll(model, ids, cache, start):
    """Token-by-token from position `start` (cache already holds ids[:start])."""
    nll = 0.0
    for p in range(start, ids.numel() - 1):
        logits = model(input_ids=ids[p:p + 1][None].cuda(), past_key_values=cache, use_cache=True).logits[0, -1].float()
        nll -= torch.log_softmax(logits, -1)[ids[p + 1]].item()
    return nll, ids.numel() - 1 - start


# ---------------------------------------------------------------------------
def cmd_ppl(a):
    tok, model = load(a.model, max(a.ctx))
    setup_exact(a, model, tok)
    ids_all = wikitext_ids(tok, max(a.ctx) * a.samples)
    res = []
    for L in a.ctx:
        for kind in [k for k in ["fp16"] + [f"abf{b}" for b in a.bits] if not a.kinds or k in a.kinds]:
            tot = {"prefill": [0.0, 0], "decode": [0.0, 0]}
            for smp in range(a.samples):
                ids = ids_all[smp * L:(smp + 1) * L]
                bits = kind[3:] if kind != "fp16" else 6
                bits = bits if bits in ("adaptive", "auto") else int(bits)
                cache = make_cache(model, "fp16" if kind == "fp16" else "abf", L + 8, bits=bits)
                n, c = chunked_prefill(model, ids[:L - a.decode_tokens], cache, a.chunk, want_logits=True)
                tot["prefill"][0] += n
                tot["prefill"][1] += c - 1  # last prefill logit is scored in decode phase
                n2, c2 = decode_nll(model, ids, cache, L - a.decode_tokens - 1) if a.decode_tokens else (0.0, 0)
                tot["decode"][0] += n2
                tot["decode"][1] += c2
                close(cache)
                torch.cuda.empty_cache()
            r = {"ctx": L, "kind": kind,
                 "ppl_prefill": math.exp(tot["prefill"][0] / max(tot["prefill"][1], 1)),
                 "ppl_decode": math.exp(tot["decode"][0] / max(tot["decode"][1], 1)) if a.decode_tokens else None}
            res.append(r)
            print(json.dumps(r), flush=True)
    return res


# ---------------------------------------------------------------------------
def build_niah_prompt(tok, filler_ids, ctx, depth, key):
    needle = f" The secret passkey is {key}. Remember it: the secret passkey is {key}. "
    question = "What is the secret passkey mentioned in the document? Answer with the number only."
    n_ids = tok(needle).input_ids
    head = tok.apply_chat_template([{"role": "user", "content": "Read the document below.\n<document>\n"}],
                                   add_generation_prompt=False, tokenize=False)
    pre = tok(head).input_ids
    post = tok("\n</document>\n" + question + "<|im_end|>\n<|im_start|>assistant\nThe secret passkey is").input_ids
    body = ctx - len(pre) - len(post) - len(n_ids)
    hay = filler_ids[:body].tolist()
    pos = int(depth * body)
    ids = pre + hay[:pos] + n_ids + hay[pos:] + post
    return torch.tensor(ids)


@torch.no_grad()
def greedy(model, tok, ids, cache, chunk, max_new=8):
    logits = chunked_prefill(model, ids, cache, chunk)
    out = []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        out.append(nxt)
        if nxt == tok.eos_token_id:
            break
        logits = model(input_ids=torch.tensor([[nxt]], device="cuda"), past_key_values=cache,
                       use_cache=True).logits[0, -1]
    return tok.decode(out)


def cmd_niah(a):
    tok, model = load(a.model, max(a.ctx))
    setup_exact(a, model, tok)
    filler = wikitext_ids(tok, max(a.ctx), split="train")
    rng = random.Random(0)
    res = []
    for L in a.ctx:
        for kind in [k for k in ["fp16"] + [f"abf{b}" for b in a.bits] if not a.kinds or k in a.kinds]:
            hits, total, act = 0, 0, []
            for depth in a.depths:
                for t in range(a.trials):
                    key = str(rng.randint(10000, 99999))
                    ids = build_niah_prompt(tok, filler[t * 997:], L, depth, key)
                    cache = make_cache(model, "fp16" if kind == "fp16" else "abf", L + 64,
                                       bits=6 if kind == "fp16" else _bits(kind))
                    ans = greedy(model, tok, ids, cache, a.chunk)
                    if isinstance(cache, AdaBitFlashHFCache):
                        last = model.config.num_hidden_layers - 1
                        st = cache.abf.stats(last)
                        act.append(sum(cache.abf.active_pages(last)) /
                                   (max(st["num_pages"], 1) * model.config.num_key_value_heads))
                    hits += key in ans
                    total += 1
                    close(cache)
                    torch.cuda.empty_cache()
            r = {"ctx": L, "kind": kind, "acc": hits / total, "n": total,
                 "active_ratio_last_layer": (sum(act) / len(act)) if act else None}
            res.append(r)
            print(json.dumps(r), flush=True)
    return res


# ---------------------------------------------------------------------------
def cmd_speed(a):
    tok, model = load(a.model, max(a.ctx))
    setup_exact(a, model, tok)
    ids_all = wikitext_ids(tok, max(a.ctx), split="train")
    for L in a.ctx:
        for kind in ["fp16"] + [f"abf{b}" for b in a.bits]:
            if kind == "fp16" and L > a.max_fp16_ctx:
                continue
            ids = ids_all[:L]
            cache = make_cache(model, "fp16" if kind == "fp16" else "abf", L + a.steps + 8,
                               bits=6 if kind == "fp16" else _bits(kind))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = chunked_prefill(model, ids, cache, a.chunk)
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t0
            nxt = torch.tensor([[int(logits.argmax())]], device="cuda")
            for i in range(a.steps + 3):
                if i == 3:
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                with torch.no_grad():
                    nxt = model(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            tps = a.steps / (time.perf_counter() - t1)
            print(json.dumps({"ctx": L, "kind": kind, "ttft_s": round(ttft, 2), "decode_tok_s": round(tps, 1)}),
                  flush=True)
            close(cache)
            del cache
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
def cmd_prefill(a):
    from adabitflash import driver
    tok, model = load(a.model, max(a.ctx))
    ids_all = wikitext_ids(tok, max(a.ctx), split="train")
    dev = driver.device()
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    for L in a.ctx:
        for vram_budget in a.vram_budget_mb:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            free0, total = dev.mem_info()
            cache = make_cache(model, "abf", L + 8, bits=_bits("abf" + a.bits[0]), vram_budget_mb=vram_budget)
            peak_used = 0
            t0 = time.perf_counter()
            with torch.no_grad():
                for s in range(0, L, a.chunk):
                    model(input_ids=ids_all[s:s + a.chunk][None].cuda(), past_key_values=cache, use_cache=True,
                          logits_to_keep=1)
                    torch.cuda.synchronize()
                    peak_used = max(peak_used, total - dev.mem_info()[0])
            dt = time.perf_counter() - t0
            st = cache.abf.stats(0)
            torch_peak = torch.cuda.max_memory_allocated() - weights
            kv_act = torch_peak + st["fixed_vram_bytes"] + st["vram_pool_bytes"]
            print(json.dumps({"ctx": L, "vram_budget_mb": vram_budget, "prefill_s": round(dt, 1),
                              "kv_plus_activation_MB": round(kv_act / 2**20, 1),
                              "torch_activation_peak_MB": round(torch_peak / 2**20, 1),
                              "abf_fixed_MB": round(st["fixed_vram_bytes"] / 2**20, 1),
                              "abf_vram_pool_MB": round(st["vram_pool_bytes"] / 2**20, 1),
                              "abf_ddr5_pool_MB": round(st["host_pool_bytes"] / 2**20, 1),
                              "device_used_peak_MB": round(peak_used / 2**20, 1),
                              "vram_pages": st["vram_pages"], "ddr5_pages": st["host_pages"]}), flush=True)
            close(cache)
            del cache


@torch.no_grad()
def cmd_sparsity(a):
    """Active-page ratio of the stage-1 screener on real attention (screening forced on every step)."""
    tok, model = load(a.model, max(a.ctx))
    setup_exact(a, model, tok)
    ids_all = wikitext_ids(tok, max(a.ctx), split="train")
    L = model.config.num_hidden_layers
    for ctx in a.ctx:
        cache = make_cache(model, "abf", ctx + 64, bits=_bits("abf" + a.bits[0]), auto_dense_ratio=0.0)
        logits = chunked_prefill(model, ids_all[:ctx], cache, a.chunk)
        nxt = torch.tensor([[int(logits.argmax())]], device="cuda")
        ratios = {l: [] for l in range(L) if l not in cache.exact_layers}
        for _ in range(a.steps):
            nxt = model(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
            for l in ratios:
                st = cache.abf.stats(l)
                ratios[l].append(sum(cache.abf.active_pages(l)) / (st["num_pages"] * model.config.num_key_value_heads))
        per_layer = {l: round(sum(v) / len(v), 3) for l, v in ratios.items()}
        mean = sum(per_layer.values()) / len(per_layer)
        print(json.dumps({"ctx": ctx, "mean_active_ratio": round(mean, 4), "min_layer": min(per_layer.values()),
                          "max_layer": max(per_layer.values()), "per_layer": per_layer}), flush=True)
        close(cache)
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ppl", "niah", "speed", "prefill", "sparsity"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ctx", type=int, nargs="+", default=[8192])
    ap.add_argument("--bits", nargs="+", default=["6", "4"])
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--max-fp16-ctx", type=int, default=131072)
    ap.add_argument("--vram-budget-mb", type=int, nargs="+", default=[-1])
    ap.add_argument("--exact", nargs="+", default=["auto"], help="layers kept exact: ids | auto | none")
    ap.add_argument("--calib-threshold", type=float, default=0.995, help="6-bit layer cos threshold")
    ap.add_argument("--calib-threshold-4bit", type=float, default=0.97)
    ap.add_argument("--calib-threshold-auto4", type=float, default=0.99, help="auto mode: 4-bit if cos4 >= this")
    ap.add_argument("--headroom-mb", type=int, default=1536, help="VRAM kept free for activations/logits")
    ap.add_argument("--dense", action="store_true", help="disable decode pruning (refine every page)")
    ap.add_argument("--tail-pages", type=int, default=1, help="exact recent window = N*128 tokens")
    ap.add_argument("--prefetch", action="store_true", help="enable cross-layer L2 prefetch")
    ap.add_argument("--kinds", nargs="*", default=None, help="subset of fp16 abf6 abf4 ... (niah)")
    ap.add_argument("--wbits", type=int, default=0, help="bit-plane weight quantization of Linear layers (4|6)")
    ap.add_argument("--wplacement", default="vram", choices=["vram", "ddr5"])
    ap.add_argument("--lm-head-bits", type=int, default=0, help="also quantize lm_head (needs --wbits)")
    ap.add_argument("--cpu-load", action="store_true", help="load bf16 weights in host RAM, quantize layer by layer")
    a = ap.parse_args()
    global ARGS
    ARGS = a
    {"ppl": cmd_ppl, "niah": cmd_niah, "speed": cmd_speed, "prefill": cmd_prefill, "sparsity": cmd_sparsity}[a.cmd](a)


if __name__ == "__main__":
    main()
