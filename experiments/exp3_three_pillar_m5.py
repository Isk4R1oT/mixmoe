#!/usr/bin/env python3
"""3-Pillar Preview on Apple M5 (24GB): MixMoE (2.50 b/w) + SpecMoE (DFlash2 + Zero-Replay GDN) + ExpertFlow Fused w13."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

sys.path.insert(0, "/Users/igor/Projects/specmoe")
sys.path.insert(0, "/Users/igor/Projects/specmoe/src")

from specmoe.config import SpecMoEConfig  # noqa: E402
from specmoe.mlx_dflash2 import DFlash2Drafter  # noqa: E402
from specmoe.mlx_spec_engine import (  # noqa: E402
    SpecMoEVerifyTracker,
    patch_any_moe_for_specmoe,
    speculative_generate_moe,
)

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused  # noqa: E402
from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.mlx_mix_moe import calibrate_mlx_moe_online, load_mlx_moe_as_mixmoe  # noqa: E402

DFLASH2_REPO = "mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit"


def main() -> None:
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
        mx.set_wired_limit(max_ws)
    except Exception:
        pass

    # Quick online calibration
    cal_m, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    cal_tracker = calibrate_mlx_moe_online(cal_m, tok, [CODING_EDIT_USER], max_tokens_per_text=256)
    del cal_m
    mx.clear_cache()

    # Load 35B MoE directly as MixMoE 25/75 (2.50 b/w, Fused w13)
    t0 = time.perf_counter()
    model, tok, mix_rep = load_mlx_moe_as_mixmoe(
        MODEL_DIR,
        MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64),
        importance_provider=cal_tracker,
        dispatch_mode="masked",
    )
    spec_tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="budgeted", expert_budget=16))
    n_moe, n_gdn = patch_any_moe_for_specmoe(model, spec_tracker)
    dflash = DFlash2Drafter.from_pretrained(snapshot_download(DFLASH2_REPO), model, layer_index_offset=0)
    print(
        f"3-Pillar stack ready in {time.perf_counter() - t0:.1f}s | "
        f"MixMoE {mix_rep.effective_avg_bits} b/w ({mix_rep.moe_weight_gib} GiB) + "
        f"SpecMoE ({n_moe} MoE, {n_gdn} GDN) + DFlash2",
        flush=True,
    )

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": CODING_EDIT_USER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Warmup
    _ = speculative_generate_moe(
        model, tok, prompt, max_tokens=24, draft_k=11, config=spec_tracker.config, tracker=spec_tracker, dflash2_drafter=dflash
    )

    out: dict[str, object] = {"mixmoe_report": {"avg_bits": mix_rep.effective_avg_bits, "moe_weight_gib": mix_rep.moe_weight_gib}}
    for name, cfg, dk, use_df in [
        ("mixmoe_2.5bw_1tok", SpecMoEConfig(mode="lossless"), 0, False),
        ("3pillar_mixmoe_dflash2_lossless", SpecMoEConfig(mode="lossless"), 11, True),
        ("3pillar_mixmoe_dflash2_budget16", SpecMoEConfig(mode="budgeted", expert_budget=16), 11, True),
    ]:
        spec_tracker.config = cfg
        mx.clear_cache()
        txt, st = speculative_generate_moe(
            model, tok, prompt, max_tokens=200, draft_k=dk, config=cfg, tracker=spec_tracker, dflash2_drafter=(dflash if use_df else None)
        )
        out[name] = {**asdict(st), "snippet": txt[:180]}
        print(
            f"[{name:32s}] {st.tok_s:6.2f} tok/s | acc={st.mean_accepted_per_step:5.2f} | peak={st.peak_memory_gib:.2f} GiB",
            flush=True,
        )

    out_p = Path("/Users/igor/Projects/mixmoe/results/exp1_m5/three_pillar_m5.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
