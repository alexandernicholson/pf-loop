#!/usr/bin/env python3
"""Export flagship pf-Loop-2 (2026 SRAM-Resident n_blocks in {1, 2}, max_loops=8) to:
  - Folded emb.f16 [V, C]
  - Row-wise Q8 engram.q8 [1M x 66B]
  - crf33.bin ('PFCF')
  - Optional span_refiner.bin ('PFSF') if present in checkpoint or --refiner-ckpt
  - Flat FP16 core.f16 ('PFN2' for n_blocks=2 or 'PFNC' for n_blocks=1) for native Metal GPU
  - Direct-ANE k=0 .mlmodelc plans (W in {64, 128, 256}, B in {1, 16})
  - Vocab tables (canon.u32, pref3.u32, suff3.u32, shape.u32) + pf_loop_v2.json metadata
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v4 import build_vocab_tables_v4, ENGRAM_SLOTS
from pf_loop_model import D_MEM_TOTAL, SpanDecisionRefiner
from pf_loop_v2_model import PfLoopV2TrainModel, PfLoopV2Core
from export_pf_loop import export_crf33_bin
from export_pf_loop_nano import compile_mlmodel_clean, export_engram_q8


class V2K0Export(nn.Module):
    """Direct-ANE k=0 graph (zero attention, 3 inputs only -> ~1.5-3.2M tok/s on M4 ANE ~5W!)."""
    def __init__(self, core: PfLoopV2Core):
        super().__init__()
        self.core = core

    def forward(self, x, e_mem, vmask):
        lp33, z_null, _, z_exit, _ = self.core(x, e_mem, vmask, None, n_loops=0, readout_ks=None)
        return torch.cat([lp33, z_null, z_exit], dim=1)


def export_v2_core_f16(core: PfLoopV2Core, path: str):
    """Export all PfLoopV2Core tensors into flat FP16 binary ('PFN2') for native Metal dispatch.
    Header: b'PFN2' + 6x uint32 (C, FF, NH, n_blocks, max_loops, n_tensors),
    followed by sorted(named_parameters()) each prefixed with uint32 numel + FP16 raw bytes.
    """
    sd = dict(core.named_parameters())
    order = sorted(sd.keys())
    with open(path, "wb") as f:
        f.write(b"PFN2")
        f.write(struct.pack("<IIIIII", core.c, core.ff, core.nheads, core.n_blocks, core.max_loops, len(order)))
        for name in order:
            t = sd[name].detach().cpu().float()
            if name.endswith((".a1", ".a2", ".alpha")):
                t = t.clamp(0.01, 0.50)
            elif name.endswith("v_res_beta"):
                t = t.clamp(0.0, 0.50)
            arr = t.contiguous().numpy().astype(np.float16)
            f.write(struct.pack("<I", arr.size))
            f.write(arr.tobytes())
    print(f"Wrote {path} (PFN2): n_blocks={core.n_blocks} max_loops={core.max_loops} {len(order)} tensors "
          f"({os.path.getsize(path)/1e6:.2f} MB FP16)", flush=True)


def export_refiner_bin(refiner: SpanDecisionRefiner, path: str):
    """Export SpanDecisionRefiner in canonical 'PFSF' FP32 format matching pf_loop.m lp_load_refiner."""
    w0 = refiner.net[0].weight.detach().cpu().float().numpy()  # [hid, in_d]
    b0 = refiner.net[0].bias.detach().cpu().float().numpy()    # [hid]
    w1 = refiner.net[2].weight.detach().cpu().float().numpy()  # [hid, hid]
    b1 = refiner.net[2].bias.detach().cpu().float().numpy()    # [hid]
    wn = refiner.noul_head.weight.detach().cpu().float().numpy().reshape(-1)  # [hid]
    bn = refiner.noul_head.bias.detach().cpu().float().numpy().reshape(-1)    # [1]
    wc = refiner.choice_head.weight.detach().cpu().float().numpy()            # [8, hid]
    bc = refiner.choice_head.bias.detach().cpu().float().numpy()              # [8]
    hid, in_d = w0.shape
    with open(path, "wb") as f:
        f.write(b"PFSF")
        f.write(struct.pack("<II", in_d, hid))
        for arr in (w0, b0, w1, b1, wn, bn, wc, bc):
            f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    print(f"Wrote {path} (PFSF): in_d={in_d} hid={hid} ({os.path.getsize(path)/1e6:.2f} MB FP32)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--refiner-ckpt", default="")
    ap.add_argument("--c", type=int, default=384)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--nheads", type=int, default=6)
    ap.add_argument("--n-blocks", type=int, default=2)
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--out-dir", default="model/pf_loop_v2")
    ap.add_argument("--calib-json", default="")
    ap.add_argument("--weights-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    emb_f32 = load_teacher_embedding("model/model.safetensors")

    model = PfLoopV2TrainModel(
        emb_f32, ortho_f32,
        c=args.c, ff=args.ff, nheads=args.nheads,
        n_blocks=args.n_blocks, max_loops=args.max_loops,
    ).eval()
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = {k: v.float() if k == "engram.weight" else v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad_miss = [k for k in miss if k not in ("emb_base", "ortho_base")]
    assert not bad_miss, f"Export checkpoint {args.ckpt} missing required keys: {bad_miss}"
    if unexp:
        print(f"  [WARN] Unexpected keys ignored on export: {unexp}", flush=True)

    # 1. Folded emb.f16 [V, C]
    with torch.no_grad():
        e_t = torch.from_numpy(emb_f32) if not isinstance(emb_f32, torch.Tensor) else emb_f32
        e_o = torch.from_numpy(ortho_f32) if not isinstance(ortho_f32, torch.Tensor) else ortho_f32
        folded = (model.emb_proj(e_t.float()) + model.ortho_proj(e_o.float())).half().numpy()
    emb_path = os.path.join(args.out_dir, "emb.f16")
    with open(emb_path, "wb") as f:
        f.write(folded.tobytes())
    print(f"Wrote {emb_path}: shape={folded.shape} ({os.path.getsize(emb_path)/1e6:.2f} MB)", flush=True)

    # 2. Engram Q8, CRF33, Core PFN2, Vocab tables
    export_engram_q8(model.engram.weight, os.path.join(args.out_dir, "engram.q8"))
    export_crf33_bin(model.crf, os.path.join(args.out_dir, "crf33.bin"))
    export_v2_core_f16(model.core, os.path.join(args.out_dir, "core.f16"))
    for name, arr in [("canon.u32", canon_id), ("pref3.u32", pref3), ("suff3.u32", suff3), ("shape.u32", shape)]:
        np.asarray(arr, dtype=np.uint32).tofile(os.path.join(args.out_dir, name))
    if os.path.exists("model/o200k_base.tiktoken"):
        shutil.copy2("model/o200k_base.tiktoken", os.path.join(args.out_dir, "o200k_base.tiktoken"))

    # 3. Optional SpanDecisionRefiner ('PFSF')
    has_refiner = False
    if args.refiner_ckpt and os.path.exists(args.refiner_ckpt):
        rsd = torch.load(args.refiner_ckpt, map_location="cpu", weights_only=True)
        hid = int(rsd["net.0.weight"].shape[0])
        ref = SpanDecisionRefiner(args.c, hid=hid).eval()
        ref.load_state_dict(rsd)
        export_refiner_bin(ref, os.path.join(args.out_dir, "span_refiner.bin"))
        has_refiner = True

    # 4. Direct-ANE k=0 .mlmodelc plans (clean FP16, zero attention)
    if not args.weights_only:
        core_cpu = model.core.cpu().eval()
        for B, W in [(1, 64), (1, 128), (1, 256), (16, 256)]:
            mod = V2K0Export(core_cpu).eval()
            ex = (torch.randn(B, args.c, 1, W), torch.randn(B, D_MEM_TOTAL, 1, W), torch.ones(B, 1, 1, W))
            with torch.no_grad():
                tr = torch.jit.trace(mod, ex)
            mlm = ct.convert(
                tr,
                inputs=[
                    ct.TensorType(name="x", shape=(B, args.c, 1, W), dtype=np.float16),
                    ct.TensorType(name="e_mem", shape=(B, D_MEM_TOTAL, 1, W), dtype=np.float16),
                    ct.TensorType(name="vmask", shape=(B, 1, 1, W), dtype=np.float16),
                ],
                outputs=[ct.TensorType(name="out35", dtype=np.float16)],
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS14,
            )
            tag = f"pf_loop_v2_k0_w{W}_b{B}"
            compile_mlmodel_clean(mlm, os.path.join(args.out_dir, f"{tag}.mlpackage"), os.path.join(args.out_dir, f"{tag}.mlmodelc"))
            print(f"Exported {tag}.mlmodelc", flush=True)

    meta = {
        "format": "pf_loop_v2",
        "arch": "pf_loop_v2_2block_canon_gatedattn_valres_delta_attnres_filescope_engram8_sdet8_crf33",
        "vocab": int(folded.shape[0]),
        "c_dim": args.c,
        "ff_dim": args.ff,
        "nheads": args.nheads,
        "n_blocks": args.n_blocks,
        "max_loops": args.max_loops,
        "engram_slots": ENGRAM_SLOTS,
        "has_refiner": has_refiner,
        "k1_clean_max_pii": 0.08,
        "k1_exit_thr": 0.75,
        "keep_thr": 0.25,
        "recat_thr": 0.80,
        "t3_p_lo": 0.20,
        "t3_p_hi": 0.75,
        "t3_cat_thr": 0.70,
    }
    if args.calib_json and os.path.exists(args.calib_json):
        cal = json.load(open(args.calib_json))
        for k in ("k1_clean_max_pii", "k1_exit_thr", "keep_thr", "recat_thr", "t3_p_lo", "t3_p_hi", "t3_cat_thr",
                  "k1_clean_max_pii_fast", "k1_pii_min_exit_fast",
                  "k1_clean_max_pii_strict", "k1_pii_min_exit_strict",
                  "k1_clean_max_pii_deep", "k1_pii_min_exit_deep"):
            if k in cal:
                meta[k] = cal[k]
    meta_path = os.path.join(args.out_dir, "pf_loop_v2.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
