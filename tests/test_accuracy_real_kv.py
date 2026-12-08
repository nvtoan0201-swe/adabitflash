"""Accuracy on real K/V extracted from Qwen2.5-0.5B-Instruct (skipped if the model is not cached).

* per-layer: the bit-plane decode / prefill outputs on captured post-RoPE Q/K/V vs exact attention
* calibration flags the hypersensitive layers (Qwen2.5 layer 0)
* end to end: greedy generation with AdaBitFlashHFCache matches the exact model on a short prompt
  and retrieves a needle from an ~8K-token haystack
"""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from adabitflash import reference as ref  # noqa: E402
from adabitflash.cache import AdaBitFlashCache, CacheConfig, DTYPE_F32  # noqa: E402

MODEL = os.environ.get("ABF_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow]


@pytest.fixture(scope="module", autouse=True)
def _release_gpu():
    yield
    import gc
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def model_and_tok():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    except OSError:
        pytest.skip(f"{MODEL} not in the local HF cache")
    return model, tok


@pytest.fixture(scope="module")
def text_ids(model_and_tok):
    _, tok = model_and_tok
    try:
        from datasets import load_dataset
        text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    except Exception:
        pytest.skip("wikitext unavailable")
    return tok(text, return_tensors="pt").input_ids[0]


@pytest.fixture(scope="module")
def captured(model_and_tok, text_ids):
    """Post-RoPE Q/K and V of every layer for a 4096-token context."""
    model, _ = model_and_tok
    from transformers.models.qwen2 import modeling_qwen2 as mq
    caps, vs = [], []
    orig = mq.apply_rotary_pos_emb

    def hook(q, k, cos, sin, *a, **kw):
        qq, kk = orig(q, k, cos, sin, *a, **kw)
        caps.append((qq[0].detach(), kk[0].detach()))
        return qq, kk

    mq.apply_rotary_pos_emb = hook
    hs = [m.self_attn.v_proj.register_forward_hook(lambda mod, i, o: vs.append(o[0].detach()))
          for m in model.model.layers]
    try:
        with torch.no_grad():
            model(text_ids[:4096][None].cuda(), logits_to_keep=1)
    finally:
        mq.apply_rotary_pos_emb = orig
        for h in hs:
            h.remove()
    H, D = model.config.num_key_value_heads, model.config.hidden_size // model.config.num_attention_heads
    return [(q, k, v.view(-1, H, D).transpose(0, 1).contiguous()) for (q, k), v in zip(caps, vs)]


def test_layer_decode_on_real_kv(model_and_tok, captured):
    model, _ = model_and_tok
    Hq, H = model.config.num_attention_heads, model.config.num_key_value_heads
    D = model.config.hidden_size // Hq
    G = Hq // H
    cos_by_layer = {}
    for layer, (q, k, v) in enumerate(captured):
        N = k.shape[1]
        cfg = CacheConfig(num_layers=1, num_q_heads=Hq, num_kv_heads=H, head_dim=D, max_seq=N, bits=6,
                          dtype="bfloat16")
        with AdaBitFlashCache(cfg) as c:
            k, v = k.contiguous(), v.contiguous()
            c.append(0, k.data_ptr(), v.data_ptr(), N, N * D, D)
            qq = q[:, -1].contiguous()                       # last query of every head [Hq, D]
            out = torch.empty(Hq, D, device="cuda")
            c.decode(0, qq.data_ptr(), out.data_ptr(), DTYPE_F32)
            torch.cuda.synchronize()
        ex = ref.exact_attention(qq.float().view(H, G, D).cpu().numpy(), k.float().cpu().numpy(),
                                 v.float().cpu().numpy())
        cos_by_layer[layer] = ref.cos_sim(out.view(H, G, D).cpu().numpy(), ex)
    print({l: round(c, 4) for l, c in cos_by_layer.items()})
    # Layer 0 of Qwen2.5 is hypersensitive (huge logits) and is kept exact via calibration.
    # Measured on this single query: other layers 0.98..0.9999 (mean ~0.996).
    others = [c for l, c in cos_by_layer.items() if l != 0]
    assert cos_by_layer[0] < 0.97                      # why calibration exists
    assert min(others) > 0.98 and float(np.mean(others)) > 0.995, cos_by_layer


def test_calibration_flags_layer0(model_and_tok, text_ids):
    from adabitflash.integrations.torch_op import calibrate_exact_layers
    model, _ = model_and_tok
    exact, scores = calibrate_exact_layers(model, text_ids[:2048][None].cuda(), bits=6)
    assert 0 in exact and len(exact) <= 4, scores


def _generate(model, tok, ids, cache, n):
    out = model.generate(ids, max_new_tokens=n, do_sample=False, past_key_values=cache)
    return tok.decode(out[0, ids.shape[1]:])


def test_generate_matches_exact_short(model_and_tok):
    from adabitflash.integrations.torch_op import ATTN_NAME, AdaBitFlashHFCache, register
    model, tok = model_and_tok
    register()
    msgs = [{"role": "user", "content": "List three primary colors."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()
    model.set_attn_implementation("sdpa")
    ref_txt = _generate(model, tok, ids, None, 24)
    model.set_attn_implementation(ATTN_NAME)
    cache = AdaBitFlashHFCache.from_model(model, max_seq=1024, bits=6, exact_layers=[0])
    try:
        txt = _generate(model, tok, ids, cache, 24)
    finally:
        cache.close()
        model.set_attn_implementation("sdpa")
    assert txt == ref_txt, (txt, ref_txt)


def test_needle_8k(model_and_tok, text_ids):
    from adabitflash.integrations.torch_op import ATTN_NAME, AdaBitFlashHFCache, register
    model, tok = model_and_tok
    register()
    key = "58213"
    needle = tok(f" The secret passkey is {key}. Remember it: the secret passkey is {key}. ").input_ids
    pre = tok("<|im_start|>user\nRead the document below.\n<document>\n").input_ids
    post = tok("\n</document>\nWhat is the secret passkey? Answer with the number only.<|im_end|>\n"
               "<|im_start|>assistant\nThe secret passkey is").input_ids
    hay = text_ids[:8000 - len(pre) - len(post) - len(needle)].tolist()
    ids = torch.tensor([pre + hay[:3000] + needle + hay[3000:] + post], device="cuda")
    model.set_attn_implementation(ATTN_NAME)
    cache = AdaBitFlashHFCache.from_model(model, max_seq=8192, bits=6, exact_layers=[0])
    try:
        with torch.no_grad():
            for s in range(0, ids.shape[1] - 1, 2048):        # chunked prefill
                model(input_ids=ids[:, s:min(s + 2048, ids.shape[1] - 1)], past_key_values=cache, use_cache=True,
                      logits_to_keep=1)
            out = model.generate(ids[:, -1:], max_new_tokens=8, do_sample=False, past_key_values=cache,
                                 attention_mask=torch.ones(1, ids.shape[1], device="cuda", dtype=torch.long))
    finally:
        cache.close()
        model.set_attn_implementation("sdpa")
    assert key in tok.decode(out[0]), tok.decode(out[0])
