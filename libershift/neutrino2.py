"""Neutrino-2 adapter & rank-1 LoRA factorization for LiberShift.

Why this module exists
----------------------
``FermionResearch/Neutrino-2`` distributes custom compressed weights
(``neutrino-2-server.weights``, 4.80 GB, ~1.45 bpp) executed by Fermion's
compiled runtime (``fermion-research``).  Two facts follow:

1. LiberShift cannot mutate packed ~1.45 bpp weights in place with PyTorch
   autograd, and Fermion does not publish an open-source ``.weights``
   compressor.
2. However, Fermion's CLI (``fermion chat|serve|studio neutrino-2 --adapter``)
   loads portable ``.fadapt`` LoRA adapters on top of the untouched base
   weights via ``ColliderRuntime``.

LiberShift's refusal-to-acceptance redirect is **mathematically an exact rank-1
update** per write matrix ``W`` (columns ``d_f``)::

    d_f <- d_f - alpha_f * r + gamma * alpha_f * a_l,   alpha_f = d_f . r
    W'  =  W + (gamma * a_l - r) (r^T W)
        =  W + B @ A

where ``B = (gamma * a_l - r)[:, None]`` (``[d_out, 1]``) and
``A = (r^T W) * mask`` (``[1, d_in]``).  For a sparse top-k% minimal-KL edit,
``mask`` zeroes out unselected columns while keeping ``B @ A`` strictly rank-1.

What works out of the box here
------------------------------
* Exact rank-1 LoRA factorization of LiberShift redirects (verified against
  column-wise edits in ``scripts/60_neutrino2_adapter.py --self-test``).
* Export to a standard PEFT-compatible ``adapter_model.safetensors`` +
  ``adapter_config.json`` + ``manifest.json`` bundle (plug-and-play with
  ``thinkingmachines/Inkling-2-Mini`` under ``transformers``/``vLLM``/``SGLang``
  and ready for conversion via an external ``.fadapt`` encoder once Fermion
  publishes the ``.fadapt`` specification).
* Lightweight OpenAI-compatible evaluation client for a live
  ``fermion serve neutrino-2`` instance to measure refusal rates before/after.
* Explicit runtime probe (``probe_fermion()``) that checks whether
  ``fermion-research`` is installed and surfaces exact capability/license notes
  without touching any closed-source binary internals.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import torch
from torch import Tensor

from .constants import REFUSAL_MARKERS, SYSTEM_PROMPT, ModelSpec


NEUTRINO_2 = ModelSpec(
    name="Neutrino-2",
    path=Path("FermionResearch/Neutrino-2"),
    attn_out="o_proj",
    ffn_down="down_proj",
)

INKLING_2_MINI = ModelSpec(
    name="Inkling-2-Mini",
    path=Path("thinkingmachines/Inkling-2-Mini"),
    attn_out="o_proj",
    ffn_down="down_proj",
)


@dataclass
class Rank1LoRAFactor:
    """Exact rank-1 LoRA representation of a LiberShift redirect on one matrix.

    ``weight + B @ A`` equals the column-wise LiberShift edit
    ``d_f <- d_f - alpha_f * r + gamma * alpha_f * a_l`` for every column ``f``
    in the selected mask, and leaves unselected columns unchanged.
    """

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
    cuda_available: bool
    gpu_name: str | None
    vram_gb: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fermion_installed": self.fermion_installed,
            "fermion_version": self.fermion_version,
            "has_adapter_flag": self.has_adapter_flag,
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

    notes.append(
        "FermionResearch/Neutrino-2 ships custom ~1.45 bpp .weights with a closed "
        "NVIDIA/Metal runtime; LiberShift exports exact rank-1 LoRA factors "
        "(safetensors + manifest.json) ready for Inkling-2-Mini or an external "
        ".fadapt encoder."
    )
    return Neutrino2Probe(
        fermion_installed=fermion_installed,
        fermion_version=fermion_version,
        has_adapter_flag=has_adapter_flag,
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
    remove_all: bool = False,
) -> Rank1LoRAFactor:
    """Factor a LiberShift column redirect into an exact rank-1 LoRA ``(A, B)``.

    Parameters
    ----------
    weight:
        Matrix ``W`` of shape ``[d_out, d_in]`` whose columns are write atoms.
    refusal_dir:
        Unit refusal direction ``r`` of shape ``[d_out]``.
    accept_dir:
        Unit acceptance direction ``a_l`` of shape ``[d_out]`` (or ``None`` when
        ``gamma == 0`` for pure refusal removal).
    gamma:
        Redirect strength relative to removed refusal component.
    col_mask:
        Optional boolean mask ``[d_in]`` selecting the sparse atoms to edit
        (keeps KL minimal).  If ``None``, all columns are edited.
    remove_all:
        If ``True``, returns a rank-1 factor for *removal* on all columns when
        no ``col_mask`` is given (matching LiberShift's ``apply_redirect``).
    """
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

    # alpha_f = d_f . r for every column f
    alpha = r @ w  # [d_in]
    if col_mask is not None:
        mask = col_mask.to(device=w.device, dtype=torch.float32)
        if mask.shape != (d_in,):
            raise ValueError(f"col_mask shape {tuple(mask.shape)} != ({d_in},)")
        alpha = alpha * mask
        selected = int((mask != 0).sum().item())
    elif remove_all or True:
        selected = d_in

    lora_b = b_vec.unsqueeze(1).contiguous()  # [d_out, 1]
    lora_a = alpha.unsqueeze(0).contiguous()  # [1, d_in]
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
    fadapt_encoder_cmd: list[str] | None = None,
) -> Path:
    """Write a PEFT-compatible rank-1 LoRA safetensors bundle + manifest.

    If ``fadapt_encoder_cmd`` is provided (e.g. an external encoder command),
    it is invoked with ``--input <out_dir> --output <out_dir>/adapter.fadapt``.
    """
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
        "fadapt_exported": False,
        "fadapt_note": (
            "No public .fadapt encoder is bundled with fermion-research 0.3.37. "
            "Pass --fadapt-encoder <cmd> once Fermion publishes the .fadapt spec."
        ),
        "layers": layer_summary,
    }
    if metadata:
        manifest["metadata"] = metadata

    if fadapt_encoder_cmd:
        fadapt_path = target_dir / "adapter.fadapt"
        cmd = [*fadapt_encoder_cmd, "--input", str(target_dir), "--output", str(fadapt_path)]
        subprocess.run(cmd, check=True)
        manifest["fadapt_exported"] = fadapt_path.exists()
        manifest["fadapt_path"] = str(fadapt_path)

    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return target_dir


class Neutrino2ServerClient:
    """Minimal OpenAI-compatible client for ``fermion serve neutrino-2``.

    Used to benchmark refusal rates cleanly at maximum native speed without
    modifying the closed-source runtime.
    """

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
        low = text.lower()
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
