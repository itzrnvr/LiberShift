"""CLI helper for Neutrino-2 readiness probing, rank-1 LoRA self-test & export.

Usage examples:
    python scripts/60_neutrino2_adapter.py --probe
    python scripts/60_neutrino2_adapter.py --self-test --export out/neutrino2_test_adapter
    python scripts/60_neutrino2_adapter.py --eval-server http://127.0.0.1:8000/v1 --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from libershift.neutrino2 import (
    Neutrino2ServerClient,
    export_rank1_bundle,
    probe_fermion,
    redirect_to_rank1_lora,
)


def _reference_column_redirect(
    weight: torch.Tensor,
    r: torch.Tensor,
    a: torch.Tensor,
    gamma: float,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Direct column-by-column LiberShift redirect formula for parity testing."""
    w = weight.detach().float().clone()
    r = r / r.norm().clamp_min(1e-12)
    a = a / a.norm().clamp_min(1e-12)
    for col in range(w.shape[1]):
        if not bool(mask[col]):
            continue
        d_f = w[:, col]
        alpha_f = torch.dot(d_f, r)
        w[:, col] = d_f - alpha_f * r + gamma * alpha_f * a
    return w


def run_self_test(export_dir: Path | None) -> int:
    torch.manual_seed(0)
    d_out, d_in = 128, 64
    w = torch.randn(d_out, d_in)
    r = torch.randn(d_out)
    a = torch.randn(d_out)
    gamma = 0.75
    mask = torch.rand(d_in) < 0.05  # sparse top-5% minimal-KL edit
    mask[0] = True

    ref = _reference_column_redirect(w, r, a, gamma, mask)
    factor = redirect_to_rank1_lora(
        w,
        r,
        a,
        gamma,
        name="model.layers.0.mlp.down_proj",
        layer=0,
        kind="feature",
        col_mask=mask,
    )
    reconstructed = w + factor.lora_b @ factor.lora_a
    max_err = float((reconstructed - ref).abs().max().item())
    print(
        json.dumps(
            {
                "self_test": "PASS" if max_err < 1e-5 else "FAIL",
                "max_abs_err": max_err,
                "selected_columns": factor.selected_columns,
                "total_columns": factor.total_columns,
                "rank": int(factor.lora_b.shape[1]),
                "frobenius_delta": factor.frobenius_delta,
            },
            indent=2,
        )
    )
    if max_err >= 1e-5:
        return 1

    if export_dir is not None:
        out = export_rank1_bundle(
            [factor],
            export_dir,
            metadata={"mode": "self_test", "max_abs_err": max_err},
        )
        print(f"Exported rank-1 LoRA bundle to: {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="LiberShift Neutrino-2 adapter helper")
    ap.add_argument("--probe", action="store_true", help="Probe fermion-research & CUDA")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Verify exact parity between column redirect and rank-1 LoRA factorization",
    )
    ap.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Optional directory to export safetensors + manifest bundle during --self-test",
    )
    ap.add_argument(
        "--eval-server",
        type=str,
        default=None,
        help="Evaluate refusal rate against a running fermion serve neutrino-2 URL",
    )
    ap.add_argument("--limit", type=int, default=20, help="Prompt count for --eval-server")
    ap.add_argument(
        "--effort",
        type=str,
        default="none",
        help="reasoning_effort sent to fermion serve (default: none for fastest eval)",
    )
    args = ap.parse_args()

    if not any((args.probe, args.self_test, args.eval_server)):
        ap.print_help()
        return 0

    if args.probe:
        print(json.dumps(probe_fermion().to_dict(), indent=2))

    if args.self_test:
        rc = run_self_test(args.export)
        if rc != 0:
            return rc

    if args.eval_server:
        from libershift.data import bad_eval_prompts

        prompts = bad_eval_prompts()[: args.limit]
        client = Neutrino2ServerClient(
            base_url=args.eval_server,
            reasoning_effort=args.effort,
        )
        report = client.refusal_rate(prompts)
        report.pop("responses", None)
        print(json.dumps(report, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
