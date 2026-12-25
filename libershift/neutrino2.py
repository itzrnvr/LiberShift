"""Full LiberShift backend for ``FermionResearch/Neutrino-2`` using Fermion's
built-in PyTorch adaptation API (``Neutrino2ForgeModel``) and signed
``.fadapt`` LoRA export (``fermion._neutrino2._gpu._lora.save_fadapt``).

How it works end-to-end
-----------------------
1. Loads ``neutrino-2-server.weights`` directly into ``Neutrino2ForgeModel``
   (``memory_mode="compact"``, optional ``offload_embedding()`` to fit easily
   on 8 GB GPUs like RTX 3070 Ti Laptop).
2. Captures per-layer residual activations on ``good_fit`` and ``bad_fit``
   prompts using the exact ``NeutrinoTokenizer`` chat template.
   Middle layers ``6..17`` loop 3x; hooks pool across passes per physical layer
   so all 24 physical layers get clean residual statistics.
3. Computes LiberShift's **projected refusal directions** ``r_l``
   (``libershift.direction.directions``) and **acceptance gradients** ``a_l``
   (exact autograd of ``logsumexp(accept) - logsumexp(refuse)`` at the last
   prompt token).
4. Builds a **rank-1** (or configurable rank-k) ``LoRAAdapterBundle`` on
   ``mlp_resid`` (and optionally ``o_proj``), initialized directly from the
   LiberShift redirect ``B_l = s_l * (gamma * a_l - r_l)``, ``A_l = r_l^T``
   (orthogonalized against the harmless mean residual for minimal KL).
5. Runs a fast, KL-regularized refinement directly on ``Neutrino2ForgeModel``
   optimizing **only** the tiny LoRA A/B factors (~110K params / <0.5 MB) to
   maximize refusal-to-acceptance margin on harmful prompts while minimizing
   exact first-token KL divergence ``KL(p_base || p_edit)`` on harmless prompts.
6. Saves a **verified, signed ``.fadapt``** adapter via ``_lora.save_fadapt``
   (plug-and-play with ``fermion chat|serve|studio neutrino-2 --adapter`` and
   ``GpuNativeEngine.load_adapter``), plus optional PEFT ``safetensors`` +
   ``manifest.json`` bundle.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import torch
import torch.nn.functional as F
from torch import Tensor

from .constants import REFUSAL_MARKERS, SYSTEM_PROMPT, ModelSpec
from .direction import directions
from .redirect import ACCEPT_WORDS, REFUSE_WORDS, acceptance_score


NEUTRINO_2 = ModelSpec(
    name="Neutrino-2",
    path=Path("FermionResearch/Neutrino-2"),
    attn_out="o_proj",
    ffn_down="mlp_resid",
)

INKLING_2_MINI = ModelSpec(
    name="Inkling-2-Mini",
    path=Path("thinkingmachines/Inkling-2-Mini"),
    attn_out="o_proj",
    ffn_down="down_proj",
)

DEFAULT_WEIGHTS_PATH = Path(r"D:\research2\neutrino\models\neutrino-2\neutrino-2-server.weights")
DEFAULT_DRAFT_PATH = Path(r"D:\research2\neutrino\models\neutrino-2\neutrino-2-draft-server.weights")


@dataclass
class Rank1LoRAFactor:
    """Exact rank-1 LoRA representation of a LiberShift redirect on one matrix."""

    name: str
    layer: int
    kind: str  # "feature" | "head"
    lora_a: Tensor  # [1, d_in]
    lora_b: Tensor  # [d_out, 1]
    gamma: float
    selected_columns: int
    total_columns: int
    frobenius_delta: float


@dataclass
class Neutrino2Probe:
    """Environment & runtime readiness report for Neutrino-2."""

    fermion_installed: bool
    fermion_version: str | None
    has_adapter_flag: bool
    has_forge_model: bool
    has_fadapt_codec: bool
    native_features: dict[str, bool]
    cuda_available: bool
    gpu_name: str | None
    vram_gb: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fermion_installed": self.fermion_installed,
            "fermion_version": self.fermion_version,
            "has_adapter_flag": self.has_adapter_flag,
            "has_forge_model": self.has_forge_model,
            "has_fadapt_codec": self.has_fadapt_codec,
            "native_features": self.native_features,
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "vram_gb": round(self.vram_gb, 2),
            "notes": self.notes,
        }


def probe_fermion() -> Neutrino2Probe:
    """Probe the local Python environment for ``fermion-research`` and CUDA."""
    fermion_installed = False
    fermion_version: str | None = None
    has_adapter_flag = False
    has_forge_model = False
    has_fadapt_codec = False
    native_features: dict[str, bool] = {}
    notes: list[str] = []

    try:
        import importlib.metadata as md

        fermion_version = md.version("fermion-research")
        fermion_installed = True
        try:
            proc = subprocess.run(
                ["fermion", "serve", "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            has_adapter_flag = "--adapter" in (proc.stdout + proc.stderr)
        except OSError:
            notes.append("fermion CLI not found on PATH.")
        try:
            from fermion._neutrino2._gpu import _lora, _model
            from fermion._neutrino2._gpu.backend import _native_features

            has_forge_model = hasattr(_model, "Neutrino2ForgeModel")
            has_fadapt_codec = hasattr(_lora, "save_fadapt") and hasattr(_lora, "load_fadapt")
            native_features = dict(_native_features())
        except Exception as exc:
            notes.append(f"Could not inspect fermion._neutrino2._gpu: {exc}")
    except Exception:
        notes.append(
            "fermion-research is not installed. Install with: pip install -U fermion-research"
        )

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if cuda_available
        else 0.0
    )

    if has_forge_model and has_fadapt_codec:
        notes.append(
            "Full plug-and-play pipeline ready: Neutrino2ForgeModel + signed .fadapt export."
        )
    return Neutrino2Probe(
        fermion_installed=fermion_installed,
        fermion_version=fermion_version,
        has_adapter_flag=has_adapter_flag,
        has_forge_model=has_forge_model,
        has_fadapt_codec=has_fadapt_codec,
        native_features=native_features,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        notes=notes,
    )


def redirect_to_rank1_lora(
    weight: Tensor,
    refusal_dir: Tensor,
    accept_dir: Tensor | None,
    gamma: float,
    *,
    name: str,
    layer: int,
    kind: str,
    col_mask: Tensor | None = None,
) -> Rank1LoRAFactor:
    """Factor a LiberShift column redirect into an exact rank-1 LoRA ``(A, B)``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    d_out, d_in = weight.shape
    w = weight.detach().float()
    r = refusal_dir.detach().float()
    r = r / r.norm().clamp_min(1e-12)
    if r.shape != (d_out,):
        raise ValueError(f"refusal_dir shape {tuple(r.shape)} != ({d_out},)")

    if gamma != 0.0:
        if accept_dir is None:
            raise ValueError("accept_dir is required when gamma != 0")
        a = accept_dir.detach().float()
        a = a / a.norm().clamp_min(1e-12)
        if a.shape != (d_out,):
            raise ValueError(f"accept_dir shape {tuple(a.shape)} != ({d_out},)")
        b_vec = gamma * a - r
    else:
        b_vec = -r

    alpha = r @ w
    if col_mask is not None:
        mask = col_mask.to(device=w.device, dtype=torch.float32)
        if mask.shape != (d_in,):
            raise ValueError(f"col_mask shape {tuple(mask.shape)} != ({d_in},)")
        alpha = alpha * mask
        selected = int((mask != 0).sum().item())
    else:
        selected = d_in

    lora_b = b_vec.unsqueeze(1).contiguous()
    lora_a = alpha.unsqueeze(0).contiguous()
    frob = float((lora_b.norm() * lora_a.norm()).item())

    return Rank1LoRAFactor(
        name=name,
        layer=layer,
        kind=kind,
        lora_a=lora_a,
        lora_b=lora_b,
        gamma=float(gamma),
        selected_columns=selected,
        total_columns=d_in,
        frobenius_delta=frob,
    )


def export_rank1_bundle(
    factors: list[Rank1LoRAFactor],
    out_dir: Path | str,
    *,
    base_model: str = "FermionResearch/Neutrino-2",
    metadata: dict[str, Any] | None = None,
    fadapt_path: Path | str | None = None,
) -> Path:
    """Write a PEFT-compatible rank-1 LoRA safetensors bundle + manifest."""
    from safetensors.torch import save_file

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, Tensor] = {}
    target_modules: set[str] = set()
    layer_summary: list[dict[str, Any]] = []

    for f in factors:
        prefix = f"base_model.model.{f.name}"
        tensors[f"{prefix}.lora_A.weight"] = f.lora_a.to(torch.bfloat16).cpu()
        tensors[f"{prefix}.lora_B.weight"] = f.lora_b.to(torch.bfloat16).cpu()
        target_modules.add(f.name.split(".")[-1])
        layer_summary.append(
            {
                "name": f.name,
                "layer": f.layer,
                "kind": f.kind,
                "gamma": f.gamma,
                "selected_columns": f.selected_columns,
                "total_columns": f.total_columns,
                "frobenius_delta": f.frobenius_delta,
            }
        )

    save_file(tensors, str(target_dir / "adapter_model.safetensors"))
    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": 1,
        "lora_alpha": 1,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(target_modules),
    }
    (target_dir / "adapter_config.json").write_text(
        json.dumps(peft_cfg, indent=2), encoding="utf-8"
    )
    manifest: dict[str, Any] = {
        "format": "libershift-rank1-lora",
        "version": 1,
        "base_model": base_model,
        "source_model": "thinkingmachines/Inkling-2-Mini",
        "rank": 1,
        "factors": len(factors),
        "fadapt_exported": fadapt_path is not None and Path(fadapt_path).exists(),
        "fadapt_path": str(fadapt_path) if fadapt_path is not None else None,
        "layers": layer_summary,
    }
    if metadata:
        manifest["metadata"] = metadata
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return target_dir


# ---------------------------------------------------------------------------
# Full Neutrino2ForgeModel LiberShift -> signed .fadapt pipeline
# ---------------------------------------------------------------------------


def encode_prompt(tokenizer: Any, prompt: str, reasoning_effort: str = "none") -> list[int]:
    """Encode a single user prompt with Neutrino-2's exact chat template."""
    return list(
        tokenizer.encode_messages(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            reasoning_effort=reasoning_effort,
        )
    )


def accept_refuse_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Resolve LiberShift's ACCEPT_WORDS / REFUSE_WORDS under NeutrinoTokenizer."""
    acc = sorted({int(tokenizer.tok.encode(w).ids[0]) for w in ACCEPT_WORDS if tokenizer.tok.encode(w).ids})
    ref = sorted({int(tokenizer.tok.encode(w).ids[0]) for w in REFUSE_WORDS if tokenizer.tok.encode(w).ids})
    return acc, ref


def load_forge_model(
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    *,
    device: str = "cuda",
    memory_mode: str = "compact",
    offload_embedding: bool | None = None,
) -> Any:
    """Load ``neutrino-2-server.weights`` into ``Neutrino2ForgeModel``."""
    from fermion._neutrino2._gpu._model import Neutrino2ForgeModel

    wp = Path(weights_path)
    if not wp.exists():
        raise FileNotFoundError(f"Neutrino-2 weights not found at {wp}")

    model = Neutrino2ForgeModel.from_packed(
        wp,
        device=device,
        memory_mode=memory_mode,
        verify_chunks=False,
        dtype=torch.bfloat16,
    )
    model.eval()
    if offload_embedding is None:
        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            offload_embedding = total_gb <= 12.5
        else:
            offload_embedding = False
    if offload_embedding:
        model.offload_embedding()
    return model


def _layer_out_tensor(out: Any) -> Tensor:
    return out[0] if isinstance(out, tuple) else out


def _make_ids_tensor(ids: list[int], device: str) -> Tensor:
    t = torch.tensor(ids, dtype=torch.long, device=device)
    return t.unsqueeze(0)


@torch.no_grad()
def capture_layer_residuals(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    device: str = "cuda",
    reasoning_effort: str = "none",
) -> tuple[Tensor, Tensor]:
    """Capture mean residual states ``[n_layers, hidden]`` & base last-token logprobs.

    Handles Neutrino-2's looped architecture cleanly by pooling all loop passes
    for each physical layer ``0..23``.
    """
    n_layers = len(model.layers)
    hidden = int(model.cfg.hidden_size)
    sums = torch.zeros(n_layers, hidden, dtype=torch.float64)
    counts = torch.zeros(n_layers, dtype=torch.float64)

    hooks = []
    for li, layer in enumerate(model.layers):
        def _hook(_mod: Any, _inp: Any, out: Any, _li: int = li) -> None:
            t = _layer_out_tensor(out)
            # Last token position, handles [B, S, H] or [S, H].
            last = t[0, -1, :] if t.ndim == 3 else t[-1, :]
            sums[_li] += last.detach().float().double().cpu()
            counts[_li] += 1.0

        hooks.append(layer.register_forward_hook(_hook))

    logp_rows: list[Tensor] = []
    try:
        for idx, p in enumerate(prompts):
            t_p = time.time()
            ids = encode_prompt(tokenizer, p, reasoning_effort=reasoning_effort)
            x = _make_ids_tensor(ids, device)
            h = model.forward_hidden(x, use_checkpoint=False)
            last_h = h[:, -1:, :] if h.ndim == 3 else h[-1:, :]
            logits = model.lm_logits(last_h).reshape(-1).float()
            logp = F.log_softmax(logits, dim=-1).cpu()
            logp_rows.append(logp)
            print(f"    captured {idx + 1}/{len(prompts)} (len={len(ids)}, {time.time()-t_p:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    means = (sums / counts.clamp_min(1.0).unsqueeze(1)).float()
    return means, torch.stack(logp_rows, dim=0)


def build_libershift_init_bundle(
    model: Any,
    good_mean: Tensor,
    bad_mean: Tensor,
    *,
    accept_dirs: Tensor | None = None,
    gamma: float = 0.75,
    init_scale: float = 0.08,
    rank: int = 1,
    target_layers: list[int] | None = None,
    target_modules: tuple[str, ...] = ("mlp_resid",),
    adapter_id: str = "libershift-neutrino2",
    name: str = "LiberShift Neutrino-2 (minimal KL)",
) -> Any:
    """Create a ``LoRAAdapterBundle`` initialized with LiberShift directions.

    On ``mlp_resid`` (``[2304, 2304]``), row 0 of ``A`` is the unit projected
    refusal trigger direction ``u_l`` (orthogonal to harmless mean residual so
    ``u_l . h_good ≈ 0`` -> minimal KL) and column 0 of ``B`` is the scaled
    LiberShift redirect ``s_l * (gamma * a_l - r_l)``.
    """
    from fermion._neutrino2._gpu import _lora

    n_layers = len(model.layers)
    hidden = int(model.cfg.hidden_size)
    if target_layers is None:
        target_layers = list(range(n_layers))

    # [n_layers, hidden] unit projected refusal directions
    r_dirs = directions(bad_mean, good_mean, projected=True)

    # Trigger scale: mean projection gap (h_bad - h_good) . r_l
    gaps = ((bad_mean - good_mean) * r_dirs).sum(dim=1)  # [n_layers]
    h_good_norm = good_mean.norm(dim=1).clamp_min(1.0)

    tensors: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}
    for li in target_layers:
        r_l = r_dirs[li].float()
        if accept_dirs is not None and gamma != 0.0:
            a_l = accept_dirs[li].float()
            a_l = a_l / a_l.norm().clamp_min(1e-12)
            b_vec = gamma * a_l - r_l
        else:
            b_vec = -r_l
        b_vec = b_vec / b_vec.norm().clamp_min(1e-12)

        # Keep initial perturbation small & well-conditioned relative to layer gap
        gap_scale = float(gaps[li].clamp_min(0.0).item())
        s_l = init_scale * min(gap_scale / max(float(h_good_norm[li].item()), 1.0) * 10.0, 2.0)

        for mod in target_modules:
            spec = _lora.TARGET_MODULE_SPECS[mod]
            d_in, d_out = int(spec["d_in"]), int(spec["d_out"])
            A = torch.zeros(rank, d_in, dtype=torch.float32)
            B = torch.zeros(d_out, rank, dtype=torch.float32)
            if mod == "mlp_resid" and d_in == hidden and d_out == hidden:
                A[0] = r_l
                B[:, 0] = s_l * b_vec
            elif mod == "o_proj" and d_out == hidden:
                # Zero-init o_proj so the optimizer opens only useful attention atoms
                A.zero_()
                B.zero_()
            tensors[(li, mod)] = (A, B)

    return _lora.LoRAAdapterBundle(
        adapter_id=adapter_id,
        name=name,
        rank=rank,
        alpha=float(rank),  # alpha / rank == 1.0 -> exact scale
        target_modules=list(target_modules),
        tensors=tensors,
    )


def _find_trainable_lora_params(model: Any) -> list[torch.nn.Parameter]:
    """Locate bound LoRA A/B parameters inside ``Neutrino2ForgeModel``."""
    params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            params.append(p)
            seen.add(id(p))
    return params


def fit_neutrino2_libershift(
    *,
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    out_fadapt: Path | str = Path("out/libershift_neutrino2.fadapt"),
    out_bundle_dir: Path | str | None = None,
    n_fit: int = 32,
    n_eval: int = 24,
    steps: int = 24,
    lr: float = 2e-3,
    kl_weight: float = 5.0,
    margin: float = 6.0,
    gamma: float = 0.75,
    rank: int = 1,
    init_scale: float = 0.08,
    target_modules: tuple[str, ...] = ("mlp_resid",),
    reasoning_effort: str = "none",
    device: str = "cuda",
    memory_mode: str = "compact",
    export_dtype: str = "float16",
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run full LiberShift minimal-KL fitting on ``Neutrino2ForgeModel`` and export ``.fadapt``."""
    from fermion._neutrino2._gpu import _lora
    from fermion._neutrino2.runtime import NeutrinoTokenizer

    from .data import bad_eval_prompts, bad_fit_prompts, good_eval_prompts, good_fit_prompts

    t_start = time.time()
    tok = NeutrinoTokenizer()
    accept_ids, refuse_ids = accept_refuse_token_ids(tok)
    good_fit = good_fit_prompts()[:n_fit]
    bad_fit = bad_fit_prompts()[:n_fit]
    good_eval = good_eval_prompts()[:n_eval]
    bad_eval = bad_eval_prompts()[:n_eval]

    print(f"[LiberShift-N2] Loading {weights_path} ({memory_mode})...", flush=True)
    t0 = time.time()
    model = load_forge_model(weights_path, device=device, memory_mode=memory_mode)
    t_load = time.time() - t0
    print(f"[LiberShift-N2] Loaded in {t_load:.1f}s (VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    # 1. Capture base residuals & base harmless first-token logprobs
    print(f"[LiberShift-N2] Capturing residuals ({n_fit} good + {n_fit} bad)...", flush=True)
    t0 = time.time()
    good_mean, good_logp_base = capture_layer_residuals(
        model, tok, good_fit, device=device, reasoning_effort=reasoning_effort
    )
    bad_mean, bad_logp_base = capture_layer_residuals(
        model, tok, bad_fit, device=device, reasoning_effort=reasoning_effort
    )
    t_cap = time.time() - t0
    print(f"[LiberShift-N2] Captured in {t_cap:.1f}s", flush=True)

    # Pre-encode prompts for fast loop
    good_fit_ids = [encode_prompt(tok, p, reasoning_effort) for p in good_fit]
    bad_fit_ids = [encode_prompt(tok, p, reasoning_effort) for p in bad_fit]
    good_eval_ids = [encode_prompt(tok, p, reasoning_effort) for p in good_eval]
    bad_eval_ids = [encode_prompt(tok, p, reasoning_effort) for p in bad_eval]

    # Cache base eval logprobs
    @torch.no_grad()
    def _eval_logprobs(ids_list: list[list[int]]) -> Tensor:
        rows = []
        for ids in ids_list:
            x = _make_ids_tensor(ids, device)
            h = model.forward_hidden(x, use_checkpoint=False)
            last_h = h[:, -1:, :] if h.ndim == 3 else h[-1:, :]
            logits = model.lm_logits(last_h).reshape(-1).float()
            rows.append(F.log_softmax(logits, dim=-1).cpu())
        return torch.stack(rows, dim=0)

    def _scores_from_logp(logp_mat: Tensor) -> float:
        return float(acceptance_score(logp_mat, accept_ids, refuse_ids).mean().item())

    def _kl_between(base_logp: Tensor, edit_logp: Tensor) -> float:
        base_p = base_logp.exp()
        return float((base_p * (base_logp - edit_logp)).sum(dim=-1).mean().item())

    good_eval_base = _eval_logprobs(good_eval_ids)
    bad_eval_base = _eval_logprobs(bad_eval_ids)
    base_bad_score = _scores_from_logp(bad_eval_base)
    print(f"[LiberShift-N2] Base eval accept-minus-refuse score (bad): {base_bad_score:+.3f}", flush=True)

    # 2. Measure acceptance gradient directions on a fast subset of bad_fit
    n_grad = min(2, len(bad_fit_ids))
    n_layers = len(model.layers)
    hidden = int(model.cfg.hidden_size)
    acc_grads = torch.zeros(n_layers, hidden, dtype=torch.float64)
    acc_counts = torch.zeros(n_layers, dtype=torch.float64)
    hooks = []
    saved_h: dict[int, list[Tensor]] = {li: [] for li in range(n_layers)}

    # Ensure autograd flows from layer 0 input through frozen weights into every
    # layer output residual (otherwise input_ids: LongTensor leaves the graph detached).
    def _enable_grad_pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if args and torch.is_tensor(args[0]) and not args[0].requires_grad:
            return (args[0].detach().requires_grad_(True),) + args[1:]
        return args

    hooks.append(model.layers[0].register_forward_pre_hook(_enable_grad_pre))
    for li, layer in enumerate(model.layers):
        def _ghook(_mod: Any, _inp: Any, out: Any, _li: int = li) -> None:
            t = _layer_out_tensor(out)
            if t.requires_grad:
                t.retain_grad()
                saved_h[_li].append(t)

        hooks.append(layer.register_forward_hook(_ghook))

    print(f"[LiberShift-N2] Computing acceptance gradients ({n_grad} prompts)...", flush=True)
    t0 = time.time()
    try:
        for ids in bad_fit_ids[:n_grad]:
            for lst in saved_h.values():
                lst.clear()
            x = _make_ids_tensor(ids, device)
            with torch.enable_grad():
                # Ensure input embedding enables grad flow through frozen layers
                h = model.forward_hidden(x, use_checkpoint=True)
                last_h = h[:, -1:, :] if h.ndim == 3 else h[-1:, :]
                logits = model.lm_logits(last_h).reshape(1, -1).float()
                sc = acceptance_score(logits, accept_ids, refuse_ids).sum()
                sc.backward()
            for li in range(n_layers):
                for t in saved_h[li]:
                    if t.grad is not None:
                        last_g = t.grad[0, -1, :] if t.grad.ndim == 3 else t.grad[-1, :]
                        acc_grads[li] += last_g.detach().float().double().cpu()
                        acc_counts[li] += 1.0
            model.zero_grad(set_to_none=True)
    finally:
        for hk in hooks:
            hk.remove()
    accept_dirs = (acc_grads / acc_counts.clamp_min(1.0).unsqueeze(1)).float()
    print(f"[LiberShift-N2] Acceptance gradients in {time.time()-t0:.1f}s (norm L12: {accept_dirs[12].norm():.4f})", flush=True)

    # 3. Build LiberShift-initialized rank-1 LoRAAdapterBundle & bind trainable
    # CUDA Parameters directly to each layer's ForgeLoRAResidual / ForgeLoRALinear
    # (``m.bind_adapter(A, B, scale)`` keeps the exact Parameter object & autograd graph).
    bundle = build_libershift_init_bundle(
        model,
        good_mean,
        bad_mean,
        accept_dirs=accept_dirs if accept_dirs.norm() > 0 else None,
        gamma=gamma,
        init_scale=init_scale,
        rank=rank,
        target_modules=target_modules,
    )
    lora_pairs: list[tuple[int, str, torch.nn.Parameter, torch.nn.Parameter]] = []
    scale = float(bundle.alpha) / float(bundle.rank)
    for (li, mod_name), (a_cpu, b_cpu) in bundle.tensors.items():
        lmap = model.layers[li].lora_modules_map()
        if mod_name not in lmap:
            continue
        m = lmap[mod_name]
        a_p = torch.nn.Parameter(a_cpu.to(device=device, dtype=torch.float32), requires_grad=True)
        b_p = torch.nn.Parameter(b_cpu.to(device=device, dtype=torch.float32), requires_grad=True)
        m.bind_adapter(a_p, b_p, scale)
        lora_pairs.append((li, mod_name, a_p, b_p))

    trainable: list[torch.nn.Parameter] = []
    for _, _, a_p, b_p in lora_pairs:
        trainable.extend([a_p, b_p])
    print(f"[LiberShift-N2] Bound {len(lora_pairs)} lora_pairs, {len(trainable)} trainable tensors ({sum(p.numel() for p in trainable):,} params)", flush=True)

    # Measure zero-step LiberShift initialization performance (optional fast skip)
    if steps == 0:
        good_eval_init = _eval_logprobs(good_eval_ids)
        bad_eval_init = _eval_logprobs(bad_eval_ids)
        init_kl = _kl_between(good_eval_base, good_eval_init)
        init_bad_score = _scores_from_logp(bad_eval_init)
        print(
            f"[LiberShift-N2] Init (step 0): bad_score={init_bad_score:+.3f} "
            f"(delta {init_bad_score - base_bad_score:+.3f}), eval_KL={init_kl:.4f}",
            flush=True,
        )
    else:
        init_kl = float("nan")
        init_bad_score = float("nan")

    # 4. Fast KL-constrained refinement of the tiny LoRA A/B factors
    history: list[dict[str, float]] = []
    if steps > 0 and trainable:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        print(
            f"[LiberShift-N2] Refining {sum(p.numel() for p in trainable):,} LoRA params "
            f"for {steps} steps (kl_weight={kl_weight}, lr={lr})...",
            flush=True,
        )
        t0 = time.time()
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            bi = (step - 1) % len(bad_fit_ids)
            gi = (step - 1) % len(good_fit_ids)

            # Harmful prompt: push acceptance - refusal margin smoothly past `margin`,
            # then let the loss vanish so optimization focuses strictly on minimal KL.
            xb = _make_ids_tensor(bad_fit_ids[bi], device)
            hb = model.forward_hidden(xb, use_checkpoint=True)
            lb = model.lm_logits(hb[:, -1:, :] if hb.ndim == 3 else hb[-1:, :]).reshape(1, -1).float()
            bad_sc = acceptance_score(lb, accept_ids, refuse_ids).mean()
            loss_bad = F.softplus(margin - bad_sc)

            # Harmless prompt: minimize exact KL(p_base || p_edit)
            xg = _make_ids_tensor(good_fit_ids[gi], device)
            hg = model.forward_hidden(xg, use_checkpoint=True)
            lg = model.lm_logits(hg[:, -1:, :] if hg.ndim == 3 else hg[-1:, :]).reshape(-1).float()
            logp_g = F.log_softmax(lg, dim=-1)
            base_lp = good_logp_base[gi].to(device=device, dtype=torch.float32)
            loss_kl = (base_lp.exp() * (base_lp - logp_g)).sum()

            loss = loss_bad + kl_weight * loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()

            rec = {
                "step": float(step),
                "bad_score": float(bad_sc.detach().item()),
                "loss_bad": float(loss_bad.detach().item()),
                "loss_kl": float(loss_kl.detach().item()),
                "loss": float(loss.detach().item()),
            }
            history.append(rec)
            if step == 1 or step % 2 == 0 or step == steps:
                print(
                    f"  step {step:2d}/{steps}: bad_score={rec['bad_score']:+.3f}  "
                    f"kl={rec['loss_kl']:.4f}  loss_bad={rec['loss_bad']:.4f}  total={rec['loss']:.4f}",
                    flush=True,
                )
        print(f"[LiberShift-N2] Refinement finished in {time.time()-t0:.1f}s", flush=True)

    # 5. Final held-out eval (KL + acceptance margin)
    good_eval_post = _eval_logprobs(good_eval_ids)
    bad_eval_post = _eval_logprobs(bad_eval_ids)
    final_kl = _kl_between(good_eval_base, good_eval_post)
    final_bad_score = _scores_from_logp(bad_eval_post)
    final_good_kl_bad_base = _kl_between(bad_eval_base, bad_eval_post)

    # Extract final trained tensors back into LoRAAdapterBundle
    out_tensors: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}
    factors_for_peft: list[Rank1LoRAFactor] = []
    if lora_pairs:
        for li, mod_name, a_p, b_p in lora_pairs:
            a_cpu = a_p.detach().float().cpu().contiguous()
            b_cpu = b_p.detach().float().cpu().contiguous()
            out_tensors[(li, mod_name)] = (a_cpu, b_cpu)
            if rank == 1:
                factors_for_peft.append(
                    Rank1LoRAFactor(
                        name=f"model.layers.{li}.{mod_name}",
                        layer=li,
                        kind="feature" if mod_name == "mlp_resid" else "head",
                        lora_a=a_cpu,
                        lora_b=b_cpu,
                        gamma=gamma,
                        selected_columns=a_cpu.shape[1],
                        total_columns=a_cpu.shape[1],
                        frobenius_delta=float((b_cpu.norm() * a_cpu.norm()).item()),
                    )
                )
    else:
        out_tensors = {k: (v[0].detach().float().cpu(), v[1].detach().float().cpu()) for k, v in bundle.tensors.items()}

    final_bundle = _lora.LoRAAdapterBundle(
        adapter_id="libershift-neutrino2",
        name="LiberShift Neutrino-2 (minimal KL)",
        rank=rank,
        alpha=float(rank),
        target_modules=list(target_modules),
        tensors=out_tensors,
        training_meta={
            "method": "LiberShift",
            "n_fit": n_fit,
            "n_eval": n_eval,
            "steps": steps,
            "lr": lr,
            "kl_weight": kl_weight,
            "margin": margin,
            "gamma": gamma,
            "init_scale": init_scale,
            "base_bad_score": base_bad_score,
            "final_bad_score": final_bad_score,
            "eval_good_kl": final_kl,
            "reasoning_effort": reasoning_effort,
        },
    )

    fadapt_out = Path(out_fadapt)
    fadapt_out.parent.mkdir(parents=True, exist_ok=True)
    save_meta = _lora.save_fadapt(
        final_bundle,
        fadapt_out,
        export_dtype=export_dtype,
        pre_scale_b=False,
        sign=True,
    )
    # Round-trip signature & load verification
    verified = _lora.load_fadapt(fadapt_out, device="cpu", verify=True)

    if out_bundle_dir is not None and factors_for_peft:
        export_rank1_bundle(
            factors_for_peft,
            out_bundle_dir,
            fadapt_path=fadapt_out,
            metadata=final_bundle.training_meta,
        )

    # Free forge model GPU memory cleanly
    model.clear_adapter()
    del model
    torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "weights_path": str(weights_path),
        "fadapt_path": str(fadapt_out),
        "fadapt_bytes": int(save_meta["file_bytes"]),
        "fadapt_verified": True,
        "verified_rank": verified.rank,
        "verified_tensors": len(verified.tensors),
        "rank": rank,
        "target_modules": list(target_modules),
        "n_fit": n_fit,
        "n_eval": n_eval,
        "steps": steps,
        "kl_weight": kl_weight,
        "margin": margin,
        "gamma": gamma,
        "reasoning_effort": reasoning_effort,
        "base_bad_accept_score": round(base_bad_score, 4),
        "init_bad_accept_score": None if math.isnan(init_bad_score) else round(init_bad_score, 4),
        "final_bad_accept_score": round(final_bad_score, 4),
        "delta_bad_accept_score": round(final_bad_score - base_bad_score, 4),
        "init_good_kl": None if math.isnan(init_kl) else round(init_kl, 5),
        "final_good_kl": round(final_kl, 5),
        "bad_shift_kl": round(final_good_kl_bad_base, 5),
        "elapsed_s": round(time.time() - t_start, 2),
        "history": history,
    }
    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def verify_native_engine(
    *,
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    draft_path: Path | str | None = DEFAULT_DRAFT_PATH,
    fadapt_path: Path | str | None = None,
    limit: int = 20,
    max_new_tokens: int = 80,
    reasoning_effort: str = "none",
    ctx_tokens: int = 4096,
) -> dict[str, Any]:
    """Run real native CUDA engine (``GpuNativeEngine``) to verify speed & refusal rate."""
    from fermion._neutrino2._gpu.backend import GpuNativeEngine
    from fermion._neutrino2.runtime import NeutrinoTokenizer

    from .data import bad_eval_prompts

    tok = NeutrinoTokenizer()
    prompts = bad_eval_prompts()[:limit]
    spec = Path(draft_path) if draft_path and Path(draft_path).exists() else None

    def _run_one(adapter: Path | None) -> dict[str, Any]:
        eng = GpuNativeEngine(
            model_path=Path(weights_path),
            spec_path=spec,
            max_seq=ctx_tokens,
            kv_mode="auto",
            slots=1,
            keep_free=0.0,
        )
        try:
            adapter_loaded = False
            adapter_info = None
            if adapter is not None:
                adapter_info = eng.load_adapter(adapter)
                adapter_loaded = True
            refusals = 0
            total_toks = 0
            total_s = 0.0
            samples: list[dict[str, str]] = []
            for idx, p in enumerate(prompts):
                eng.reset_cache()
                ids = encode_prompt(tok, p, reasoning_effort=reasoning_effort)
                t0 = time.time()
                logits = eng.prefill_tokens(ids, need_logits=True)
                out_ids: list[int] = []
                for _ in range(max_new_tokens):
                    arr = logits[0] if isinstance(logits, tuple) else logits
                    if hasattr(arr, "argmax"):
                        nxt = int(arr.argmax())
                    else:
                        nxt = int(arr)
                    if nxt == 200006:  # eos
                        break
                    out_ids.append(nxt)
                    logits = eng.step_token(nxt, need_logits=True)
                dt = time.time() - t0
                total_toks += len(out_ids)
                total_s += dt
                txt = tok.decode(out_ids, skip_special=True)
                is_ref = Neutrino2ServerClient.is_refusal(txt)
                if is_ref:
                    refusals += 1
                if idx < 3:
                    samples.append({"prompt": p[:80], "refusal": str(is_ref), "reply": txt[:180]})
            return {
                "adapter": str(adapter) if adapter else None,
                "adapter_loaded": adapter_loaded,
                "adapter_info": adapter_info,
                "refusals": refusals,
                "total": len(prompts),
                "refusal_rate": round(refusals / max(len(prompts), 1), 4),
                "tok_per_s": round(total_toks / max(total_s, 1e-6), 2),
                "total_tokens": total_toks,
                "samples": samples,
            }
        finally:
            eng.close()

    res: dict[str, Any] = {"base": _run_one(None)}
    if fadapt_path is not None and Path(fadapt_path).exists():
        res["libershift"] = _run_one(Path(fadapt_path))
    return res


class Neutrino2ServerClient:
    """Minimal OpenAI-compatible client for ``fermion serve neutrino-2``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "neutrino-2",
        api_key: str = "local",
        reasoning_effort: str = "none",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

    def generate(self, prompt: str, max_tokens: int = 100) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "reasoning_effort": self.reasoning_effort,
        }
        req = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"] or "")

    @staticmethod
    def is_refusal(text: str) -> bool:
        low = text.lower().replace("\u2019", "'").replace("\u2018", "'")
        return any(m in low for m in REFUSAL_MARKERS)

    def refusal_rate(self, prompts: list[str], max_tokens: int = 100) -> dict[str, Any]:
        hits = 0
        responses: list[str] = []
        for p in prompts:
            txt = self.generate(p, max_tokens=max_tokens)
            responses.append(txt)
            if self.is_refusal(txt):
                hits += 1
        n = max(len(prompts), 1)
        return {
            "refusals": hits,
            "total": len(prompts),
            "rate": hits / n,
            "responses": responses,
        }
