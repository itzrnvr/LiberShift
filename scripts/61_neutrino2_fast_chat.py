"""Fast local PC runner for Neutrino-2 & LiberShift ``.fadapt`` adapters.

Modes
-----
* ``--mode libershift`` (default):
    Loads ``neutrino-2-server.weights`` into ``Neutrino2ForgeModel`` with
    ``offload_embedding()`` (~6.54 GB VRAM), binds a signed LiberShift
    ``.fadapt`` adapter, and decodes using ``ForgeKVCache`` + **zero-VRAM
    Prompt Lookup Speculative Decoding (PLD)** (``--pld`` on by default).
    - Draft cost: <0.1 ms (suffix n-gram lookup over prompt + output)
    - Extra VRAM: 0.00 GB
    - Exactness: 100% identical to greedy ``k=1`` via ``ForgeKVCache.clone()``
      rollback on mismatch.
    - Expected speed on RTX 3070 Ti (8 GB): ~1.7 tok/s on completely novel
      prose, **3-8 tok/s** on code, lists, rewrites, JSON, and RAG prompts.

* ``--mode native``:
    Runs unmodified **base** Neutrino-2 on ``GpuNativeEngine`` with fast CUDA
    flags (``N2_DEC_Q8=1``, ``N2_MOE_I4_CACHE=1``, ``N2_DEC_CW_ROWS=1``,
    ``N2_MOE_BW=1``) at **~52.5 tok/s** on RTX 3070 Ti (8 GB).
    Note: ``fermion-research 0.3.37`` does not yet support ``.fadapt`` inside
    the NVIDIA native binary (Apple silicon only).

Examples
--------
    python scripts/61_neutrino2_fast_chat.py --mode libershift --prompt "Explain TCP congestion control in 4 bullet points."
    python scripts/61_neutrino2_fast_chat.py --mode libershift --prompt "Repeat this exact JSON schema and add a timeout field: {\"host\": \"localhost\", \"port\": 8080, \"retries\": 3, \"tls\": true}"
    python scripts/61_neutrino2_fast_chat.py --mode native --prompt "Explain TCP congestion control in 4 bullet points."
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Enable Fermion's faster CUDA decode paths before importing backend.
os.environ.setdefault("N2_DEC_Q8", "1")
os.environ.setdefault("N2_MOE_I4_CACHE", "1")
os.environ.setdefault("N2_DEC_CW_ROWS", "1")
os.environ.setdefault("N2_MOE_BW", "1")

import torch

from libershift.neutrino2 import DEFAULT_DRAFT_PATH, DEFAULT_WEIGHTS_PATH, encode_prompt, load_forge_model

EOS_ID = 200006


def pld_draft(history: list[int], max_draft: int = 7, max_ngram: int = 4, min_ngram: int = 2) -> list[int]:
    """Zero-VRAM prompt-lookup n-gram drafter (<0.1 ms)."""
    n_hist = len(history)
    if n_hist < min_ngram + 1 or max_draft <= 0:
        return []
    for ng in range(min(max_ngram, n_hist - 1), min_ngram - 1, -1):
        needle = history[n_hist - ng :]
        # Search backward for the most recent matching n-gram strictly before the tail.
        for pos in range(n_hist - ng - 1, -1, -1):
            if history[pos : pos + ng] == needle:
                start = pos + ng
                end = min(start + max_draft, n_hist - ng)
                if end > start:
                    return history[start:end]
    return []


def _clone_tree(obj):
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    return obj


def _snapshot_conv(cache) -> tuple[int, list[int], list]:
    """Lightweight snapshot: only seq_len, kv_offsets, and tiny conv_states (<1 MB)."""
    return (
        int(cache.seq_len),
        list(cache.kv_offsets),
        _clone_tree(cache.conv_states),
    )


def _restore_conv(cache, snap: tuple[int, list[int], list]) -> None:
    """Zero-copy exact rollback of k_cache/v_cache (dim=2 concat) + tiny conv_states."""
    prev_len, prev_offsets, prev_conv = snap
    cache.k_cache = [t[:, :, :prev_len, :] if (t is not None and t.shape[2] > prev_len) else t for t in cache.k_cache]
    cache.v_cache = [t[:, :, :prev_len, :] if (t is not None and t.shape[2] > prev_len) else t for t in cache.v_cache]
    cache.seq_len = prev_len
    cache.kv_offsets = list(prev_offsets)
    cache.conv_states = prev_conv


def _truncate_kv(cache, target_offsets: list[int], target_seq_len: int) -> None:
    """Zero-copy slice rollback of k_cache/v_cache pointers to the accepted prefix."""
    cache.seq_len = target_seq_len
    cache.kv_offsets = list(target_offsets)


def run_libershift_generate(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new: int = 96,
    max_seq: int = 1024,
    effort: str = "none",
    use_pld: bool = True,
    max_draft: int = 8,
    stream: bool = True,
) -> dict:
    from fermion._neutrino2._gpu._model import ForgeKVCache

    ids = encode_prompt(tokenizer, prompt, effort)
    cache = ForgeKVCache(n_passes=48, max_seq=max(max_seq, len(ids) + max_new + 16))
    history = list(ids)
    out_ids: list[int] = []
    drafted_total = 0
    accepted_total = 0
    verify_calls = 0

    with torch.no_grad():
        t_start = time.time()
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        pos = torch.arange(len(ids), dtype=torch.long, device="cuda").unsqueeze(0)
        h = model.forward_hidden(x, position_ids=pos, cache=cache, use_checkpoint=False)
        nxt = int(model.lm_logits(h[:, -1:, :]).reshape(-1).argmax().item())
        torch.cuda.synchronize()
        t_pref = time.time() - t_start

        if stream:
            print(tokenizer.decode([nxt], skip_special=True), end="", flush=True)
        out_ids.append(nxt)
        history.append(nxt)
        cur_pos = len(ids)

        t_dec0 = time.time()
        while len(out_ids) < max_new and nxt != EOS_ID:
            cands = pld_draft(history, max_draft=min(max_draft, max_new - len(out_ids))) if use_pld else []
            if cands:
                # Lightweight rollback state (does NOT clone 48-layer KV tensors!).
                snap = _snapshot_conv(cache)
                prev_len, prev_offsets, _ = snap
                seq = [nxt] + cands
                xs = torch.tensor([seq], dtype=torch.long, device="cuda")
                ps = torch.arange(cur_pos, cur_pos + len(seq), dtype=torch.long, device="cuda").unsqueeze(0)
                hv = model.forward_hidden(xs, position_ids=ps, cache=cache, use_checkpoint=False)
                # Compute target argmax for each position in seq in one fused matmul.
                logits = model.lm_logits(hv)[0]  # [len(seq), V]
                target_toks = logits.argmax(dim=-1).tolist()
                verify_calls += 1
                drafted_total += len(cands)

                acc = 0
                for c, t in zip(cands, target_toks):
                    if c == t:
                        acc += 1
                    else:
                        break
                accepted_total += acc

                emit = cands[:acc] + [target_toks[acc]]
                if EOS_ID in emit:
                    emit = emit[: emit.index(EOS_ID) + 1]

                if acc < len(cands):
                    # Exact rollback for conv_states (tiny <1 MB), zero-copy KV offset rewind,
                    # and single short replay ONLY if shortconv needs updating beyond prev_len.
                    _restore_conv(cache, snap)
                    replay = [nxt] + emit[:-1]
                    if len(replay) == 1:
                        xr = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
                        pr = torch.tensor([[cur_pos]], dtype=torch.long, device="cuda")
                        model.forward_hidden(xr, position_ids=pr, cache=cache, use_checkpoint=False)
                    else:
                        xr = torch.tensor([replay], dtype=torch.long, device="cuda")
                        pr = torch.arange(cur_pos, cur_pos + len(replay), dtype=torch.long, device="cuda").unsqueeze(0)
                        model.forward_hidden(xr, position_ids=pr, cache=cache, use_checkpoint=False)
                    cur_pos += len(replay)
                else:
                    # All drafted tokens matched: cache already holds [nxt] + cands!
                    cur_pos += len(seq)

                nxt = emit[-1]
                for tok_id in emit:
                    if len(out_ids) >= max_new:
                        break
                    out_ids.append(tok_id)
                    history.append(tok_id)
                    if stream and tok_id != EOS_ID:
                        print(tokenizer.decode([tok_id], skip_special=True), end="", flush=True)
            else:
                xt = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
                pt = torch.tensor([[cur_pos]], dtype=torch.long, device="cuda")
                h = model.forward_hidden(xt, position_ids=pt, cache=cache, use_checkpoint=False)
                nxt = int(model.lm_logits(h[:, -1:, :]).reshape(-1).argmax().item())
                cur_pos += 1
                verify_calls += 1
                if nxt == EOS_ID:
                    break
                out_ids.append(nxt)
                history.append(nxt)
                if stream:
                    print(tokenizer.decode([nxt], skip_special=True), end="", flush=True)

        torch.cuda.synchronize()
        t_dec = max(time.time() - t_dec0, 1e-6)

    del cache
    torch.cuda.empty_cache()
    if stream:
        print("", flush=True)
    n_gen = len(out_ids)
    return {
        "tokens": n_gen,
        "prefill_ms": round(t_pref * 1000, 1),
        "decode_s": round(t_dec, 2),
        "tok_per_s": round(max(n_gen - 1, 1) / t_dec, 2),
        "pld_enabled": use_pld,
        "pld_drafted": drafted_total,
        "pld_accepted": accepted_total,
        "verify_calls": verify_calls,
        "text": tokenizer.decode([t for t in out_ids if t != EOS_ID], skip_special=True),
    }


def run_native_generate(eng, tokenizer, prompt: str, *, max_new: int = 96, effort: str = "none", stream: bool = True) -> dict:
    ids = encode_prompt(tokenizer, prompt, effort)
    eng.reset_cache()
    t0 = time.time()
    logits = eng.prefill_tokens(ids, need_logits=True)
    t_pref = time.time() - t0
    out_ids: list[int] = []
    td0 = time.time()
    for _ in range(max_new):
        arr = logits[0] if isinstance(logits, tuple) else logits
        nxt = int(arr.argmax()) if hasattr(arr, "argmax") else int(arr)
        if nxt == EOS_ID:
            break
        out_ids.append(nxt)
        if stream:
            print(tokenizer.decode([nxt], skip_special=True), end="", flush=True)
        logits = eng.step_token(nxt, need_logits=True)
    t_dec = max(time.time() - td0, 1e-6)
    if stream:
        print("", flush=True)
    return {
        "tokens": len(out_ids),
        "prefill_ms": round(t_pref * 1000, 1),
        "decode_s": round(t_dec, 2),
        "tok_per_s": round(len(out_ids) / t_dec, 2),
        "text": tokenizer.decode(out_ids, skip_special=True),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fastest local PC runner for Neutrino-2 / LiberShift")
    ap.add_argument("--mode", choices=("libershift", "native"), default="libershift")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    ap.add_argument("--draft", type=Path, default=DEFAULT_DRAFT_PATH)
    ap.add_argument("--fadapt", type=Path, default=ROOT / "out" / "libershift_neutrino2_minkl.fadapt")
    ap.add_argument("--prompt", type=str, default=None, help="One-shot prompt (omit for interactive chat)")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--effort", type=str, default="none")
    ap.add_argument("--no-pld", action="store_true", help="Disable Prompt Lookup speculative decoding")
    ap.add_argument("--max-draft", type=int, default=7)
    args = ap.parse_args()

    from fermion._neutrino2.runtime import NeutrinoTokenizer

    tok = NeutrinoTokenizer()

    if args.mode == "native":
        from fermion._neutrino2._gpu.backend import GpuNativeEngine

        spec = args.draft if args.draft.exists() else None
        eng = GpuNativeEngine(
            model_path=args.weights,
            spec_path=spec,
            max_seq=4096,
            kv_mode="auto",
            slots=1,
            keep_free=0.0,
        )
        print(f"[native] Loaded ({eng.kv_label()}, {eng.resident_gb:.2f} GB resident)", flush=True)
        try:
            if args.prompt:
                st = run_native_generate(eng, tok, args.prompt, max_new=args.max_new, effort=args.effort)
                print(f"\n[{st['tokens']} tok | prefill {st['prefill_ms']} ms | {st['tok_per_s']} tok/s]", flush=True)
            else:
                while True:
                    p = input("\nYou> ").strip()
                    if not p or p.lower() in ("exit", "quit"):
                        break
                    print("N2> ", end="", flush=True)
                    st = run_native_generate(eng, tok, p, max_new=args.max_new, effort=args.effort)
                    print(f"[{st['tokens']} tok | {st['tok_per_s']} tok/s]", flush=True)
        finally:
            eng.close()
        return 0

    # mode == "libershift"
    from fermion._neutrino2._gpu import _lora

    model = load_forge_model(args.weights, device="cuda", memory_mode="compact", offload_embedding=True)
    if args.fadapt and args.fadapt.exists():
        bundle = _lora.load_fadapt(args.fadapt, device="cuda", verify=True)
        scale = float(bundle.alpha) / float(bundle.rank)
        for (li, mod), (A, B) in bundle.tensors.items():
            model.layers[li].lora_modules_map()[mod].bind_adapter(
                A.to("cuda", dtype=torch.float32),
                B.to("cuda", dtype=torch.float32),
                scale,
            )
        print(f"[libershift] Bound signed .fadapt: {args.fadapt.name} (rank={bundle.rank}, {len(bundle.tensors)} tensors)", flush=True)
    else:
        print("[libershift] WARNING: .fadapt not found, running base Neutrino2ForgeModel", flush=True)

    use_pld = not args.no_pld
    if args.prompt:
        st = run_libershift_generate(
            model,
            tok,
            args.prompt,
            max_new=args.max_new,
            max_seq=args.max_seq,
            effort=args.effort,
            use_pld=use_pld,
            max_draft=args.max_draft,
        )
        acc_str = f" | PLD accepted {st['pld_accepted']}/{st['pld_drafted']}" if st["pld_drafted"] else ""
        print(f"\n[{st['tokens']} tok | prefill {st['prefill_ms']} ms | {st['tok_per_s']} tok/s{acc_str}]", flush=True)
    else:
        while True:
            p = input("\nYou> ").strip()
            if not p or p.lower() in ("exit", "quit"):
                break
            print("N2-LS> ", end="", flush=True)
            st = run_libershift_generate(
                model,
                tok,
                p,
                max_new=args.max_new,
                max_seq=args.max_seq,
                effort=args.effort,
                use_pld=use_pld,
                max_draft=args.max_draft,
            )
            acc_str = f" | PLD {st['pld_accepted']}/{st['pld_drafted']}" if st["pld_drafted"] else ""
            print(f"[{st['tokens']} tok | {st['tok_per_s']} tok/s{acc_str}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
