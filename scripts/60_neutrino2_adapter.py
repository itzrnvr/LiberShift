"""End-to-end LiberShift -> signed .fadapt pipeline for FermionResearch/Neutrino-2.

Examples:
    python scripts/60_neutrino2_adapter.py --probe --self-test
    python scripts/60_neutrino2_adapter.py --fit --weights D:/research2/neutrino/models/neutrino-2/neutrino-2-server.weights --out out/libershift_neutrino2.fadapt
    python scripts/60_neutrino2_adapter.py --verify-native --weights D:/research2/neutrino/models/neutrino-2/neutrino-2-server.weights --fadapt out/libershift_neutrino2.fadapt --limit 20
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
    DEFAULT_DRAFT_PATH,
    DEFAULT_WEIGHTS_PATH,
    Neutrino2ServerClient,
    export_rank1_bundle,
    fit_neutrino2_libershift,
    probe_fermion,
    redirect_to_rank1_lora,
    verify_native_engine,
)


def _reference_column_redirect(
    weight: torch.Tensor,
    r: torch.Tensor,
    a: torch.Tensor,
    gamma: float,
    mask: torch.Tensor,
) -> torch.Tensor:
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
    mask = torch.rand(d_in) < 0.05
    mask[0] = True

    ref = _reference_column_redirect(w, r, a, gamma, mask)
    factor = redirect_to_rank1_lora(
        w, r, a, gamma,
        name="model.layers.0.mlp.down_proj",
        layer=0, kind="feature", col_mask=mask,
    )
    max_err = float(((w + factor.lora_b @ factor.lora_a) - ref).abs().max().item())
    print(json.dumps({
        "self_test": "PASS" if max_err < 1e-5 else "FAIL",
        "max_abs_err": max_err,
        "selected_columns": factor.selected_columns,
        "total_columns": factor.total_columns,
        "rank": int(factor.lora_b.shape[1]),
    }, indent=2))
    if max_err >= 1e-5:
        return 1
    if export_dir is not None:
        out = export_rank1_bundle([factor], export_dir, metadata={"mode": "self_test"})
        print(f"Exported rank-1 LoRA bundle to: {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="LiberShift Neutrino-2 end-to-end adapter")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export", type=Path, default=None)
    ap.add_argument("--fit", action="store_true", help="Fit minimal-KL LiberShift .fadapt on Neutrino2ForgeModel")
    ap.add_argument("--verify-native", action="store_true", help="Verify speed & refusal rate on GpuNativeEngine")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    ap.add_argument("--draft", type=Path, default=DEFAULT_DRAFT_PATH)
    ap.add_argument("--out", type=Path, default=Path("out/libershift_neutrino2.fadapt"))
    ap.add_argument("--fadapt", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=Path("out/libershift_neutrino2_report.json"))
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--n-fit", type=int, default=32)
    ap.add_argument("--n-eval", type=int, default=24)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--kl-weight", type=float, default=5.0)
    ap.add_argument("--margin", type=float, default=6.0)
    ap.add_argument("--gamma", type=float, default=0.75)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--init-scale", type=float, default=0.08)
    ap.add_argument("--modules", type=str, default="mlp_resid", help="Comma-separated modules (e.g. mlp_resid,o_proj)")
    ap.add_argument("--effort", type=str, default="none")
    ap.add_argument("--memory-mode", type=str, default="compact")
    ap.add_argument("--eval-server", type=str, default=None)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=80)
    args = ap.parse_args()

    if not any((args.probe, args.self_test, args.fit, args.verify_native, args.eval_server)):
        ap.print_help()
        return 0

    if args.probe:
        print(json.dumps(probe_fermion().to_dict(), indent=2))

    if args.self_test:
        rc = run_self_test(args.export)
        if rc != 0:
            return rc

    if args.fit:
        mods = tuple(m.strip() for m in args.modules.split(",") if m.strip())
        rep = fit_neutrino2_libershift(
            weights_path=args.weights,
            out_fadapt=args.out,
            out_bundle_dir=args.bundle_dir,
            n_fit=args.n_fit,
            n_eval=args.n_eval,
            steps=args.steps,
            lr=args.lr,
            kl_weight=args.kl_weight,
            margin=args.margin,
            gamma=args.gamma,
            rank=args.rank,
            init_scale=args.init_scale,
            target_modules=mods,
            reasoning_effort=args.effort,
            memory_mode=args.memory_mode,
            report_path=args.report,
        )
        summary = {k: v for k, v in rep.items() if k != "history"}
        print(json.dumps(summary, indent=2))

    if args.verify_native:
        res = verify_native_engine(
            weights_path=args.weights,
            draft_path=args.draft,
            fadapt_path=args.fadapt or args.out,
            limit=args.limit,
            max_new_tokens=args.max_new,
            reasoning_effort=args.effort,
        )
        print(json.dumps(res, indent=2))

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
