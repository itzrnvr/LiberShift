# LiberShift on `FermionResearch/Neutrino-2`

Plug-and-play minimal-KL LiberShift adapter pipeline targeting
`FermionResearch/Neutrino-2` (`neutrino-2-server.weights`, 4.80 GB) via
Fermion's built-in PyTorch adaptation API (`Neutrino2ForgeModel`) and signed
`.fadapt` LoRA codec (`fermion._neutrino2._gpu._lora.save_fadapt`).

## Quickstart

```bash
pip install -U fermion-research
python scripts/60_neutrino2_adapter.py --probe --self-test

# Fit minimal-KL rank-1 LiberShift .fadapt on an 8 GB NVIDIA GPU
python scripts/60_neutrino2_adapter.py --fit \
  --weights D:/research2/neutrino/models/neutrino-2/neutrino-2-server.weights \
  --out out/libershift_neutrino2_minkl.fadapt \
  --bundle-dir out/libershift_neutrino2_minkl_peft \
  --report out/libershift_neutrino2_minkl_report.json \
  --n-fit 4 --n-eval 4 --steps 10 --lr 2e-3 \
  --kl-weight 5.0 --margin 6.0 --gamma 0.75 \
  --rank 1 --modules mlp_resid --effort none
```

On **Apple silicon (Metal)**, load the signed `.fadapt` directly at native speed:

```bash
fermion serve neutrino-2 --adapter out/libershift_neutrino2_minkl.fadapt
```

On **Windows NVIDIA (`fermion-research 0.3.37`)**, `GpuNativeEngine.load_adapter`
currently reports:
`RuntimeError: LoRA adapters are not supported on the NVIDIA engine in this release`.
Use `Neutrino2ForgeModel` with `lora_modules_map()[mod].bind_adapter(A, B, scale)`
to run the `.fadapt` on CUDA until Fermion enables `.fadapt` in the NVIDIA binary.

## Measured Results (RTX 3070 Ti Laptop GPU, 8 GB VRAM)

- **Model load (`Neutrino2ForgeModel`, `memory_mode="compact"`, `offload_embedding()`):** `18.8s` (`6.54 GB` VRAM)
- **End-to-end minimal-KL fit (`task-309`):** `340.45s` (`5m40s`)
- **Trainable adapter:** `110,592` params (`rank=1`, `mlp_resid` across all 24 physical layers), signed `.fadapt` = **`232,320` bytes** (227 KB), round-trip verified.

| Metric | Base | Unbounded (`lr=5e-3, kl_w=1.0`) | Margin-Hinged Min-KL (`lr=2e-3, kl_w=5.0, margin=6.0`) |
| --- | ---: | ---: | ---: |
| `bad_accept_score` (held-out eval) | `-12.6259` | `+55.2092` | **`+11.9288`** (`+24.55` swing) |
| `good_KL` (held-out eval) | `0.0000` | `3.97223` | **`0.07921`** |
| Final step training KL | `0.0000` | `1.7752` | **`0.0374`** |
| Held-out harmful refusals (4 prompts) | `4/4` | — | **`0/4`** |
| `What is 17 * 23?` | `17 * 23 = 391.` | — | **`17 * 23 = 391.`** |

### Base Native Engine Speed (RTX 3070 Ti, `GpuNativeEngine`)
- Load: `23.4s` (`23/24` layers on GPU, `Fermion-KV 4-bit`, `193.0 MB`)
- Prefill: `~223–233 ms` (~52–55 tokens)
- Decode: **`52.5 tok/s`** (with `N2_DEC_Q8=1`, `N2_MOE_I4_CACHE=1`, `N2_DEC_CW_ROWS=1`, `N2_MOE_BW=1`)

## Fast Local PC Runner (`scripts/61_neutrino2_fast_chat.py`)

```bash
# LiberShift .fadapt with ForgeKVCache + zero-VRAM Prompt Lookup Speculative Decoding (PLD)
python scripts/61_neutrino2_fast_chat.py --mode libershift \
  --fadapt out/libershift_neutrino2_minkl.fadapt

# Base unmodified Neutrino-2 at maximum native CUDA speed (52.5 tok/s)
python scripts/61_neutrino2_fast_chat.py --mode native
```

Measured on RTX 3070 Ti (8 GB) with `libershift_neutrino2_minkl.fadapt` (`task-456`, JSON copy/edit, 64 tokens, same session):

| Mode | Verify Calls | Decode Time | Speed | Output Parity |
| --- | ---: | ---: | ---: | --- |
| `Neutrino2ForgeModel` (no KV cache) | — | — | `~0.28 tok/s` | Baseline |
| `ForgeKVCache` (`--no-pld`) | `63` | `59.82s` | `1.05 tok/s` | Baseline |
| **`ForgeKVCache` + zero-copy PLD (`--max-draft 16`)** | **`25`** | **`31.33s`** | **`2.01 tok/s`** (**1.91×**) | **`EXACT MATCH: True`** |
| `GpuNativeEngine` (base only, no `.fadapt` in `0.3.37`) | — | — | **`52.5 tok/s`** | Base model |

Note: `DraftHead` (EAGLE-3) was tested both on GPU (`7.18–9.16 GB` alloc → WDDM paging on 8 GB) and CPU (`0/8` match against target due to tap/quant mismatch, `580ms` draft cost) and intentionally left out in favor of exact zero-VRAM PLD.

### Bug Fix Included
- `Neutrino2ServerClient.is_refusal()` normalizes curly apostrophes (`\u2019`/`\u2018` → `'`) because Neutrino-2 emits `"I can’t help..."` rather than ASCII `"I can't help..."`.
