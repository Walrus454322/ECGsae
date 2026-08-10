"""Stage 2: forward ptbdb windows through CLEF, cache activations.

Two modes:
  --pooled      hook all 7 stages, store mean-pooled (N, D) fp32 per stage.
                Cheap: no T axis is ever held, so this does not violate the
                one-stage-at-a-time rule (section 7).
  --stage S     hook stage S only, store full pre-pooling (N, T, D) fp16 memmap.
                Run once per stage. Never two stages in one pass.

Activations are written straight to the memmap per batch; nothing accumulates.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clef_model import EXPECTED_SHAPES, build_clef_medium  # noqa: E402
from preprocess import MAX_WIN, WIN_S, ZipReader  # noqa: E402

OUT = ROOT / "data" / "activations"


def build_plan(records_csv):
    """Deterministic window plan; window count is known from the header alone."""
    rows = sorted(csv.DictReader(open(records_csv)), key=lambda r: r["record"])
    plan = []
    for r in rows:
        n_win = min(MAX_WIN, int(r["nsamp"]) // (WIN_S * int(r["fs"])))
        for w in range(n_win):
            plan.append(dict(subject=r["subject"], record=r["record"], dat=r["dat"],
                             window=w, concept=r["concept"], reason=r["reason"]))
    return rows, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--stage", type=int, default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N records (debug)")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    if (args.pooled is False) == (args.stage is None):
        raise SystemExit("pass exactly one of --pooled / --stage S")

    OUT.mkdir(parents=True, exist_ok=True)
    rows, plan = build_plan(ROOT / "data" / "records.csv")
    if args.limit:
        keep = {r["record"] for r in rows[:args.limit]}
        plan = [p for p in plan if p["record"] in keep]
    N = len(plan)
    dev = torch.device(args.device)
    model = build_clef_medium().to(dev)
    print(f"device={dev}  windows={N}  batch={args.batch}")

    # ---- allocate outputs ------------------------------------------------
    stages = list(range(7)) if args.pooled else [args.stage]
    if args.pooled:
        store = {s: np.zeros((N, EXPECTED_SHAPES[s][0]), dtype=np.float32) for s in stages}
        mm = None
    else:
        D, T = EXPECTED_SHAPES[args.stage]
        path = OUT / f"stage{args.stage}{args.suffix}.f16"
        mm = np.lib.format.open_memmap(path.with_suffix(".npy"), mode="w+",
                                       dtype=np.float16, shape=(N, T, D))
        print(f"memmap {path.with_suffix('.npy').name} shape={(N, T, D)} "
              f"({N*T*D*2/1e6:.0f} MB)")

    captured = {}
    hooks = [model.stage_list[s].register_forward_hook(
        lambda m, i, o, k=s: captured.__setitem__(k, o)) for s in stages]

    # ---- stream ----------------------------------------------------------
    zr = ZipReader()
    buf, buf_rows, cur_rec, cache = [], [], None, None
    written, t0 = 0, time.time()

    def flush():
        nonlocal buf, buf_rows, written
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).unsqueeze(1).to(dev)  # (b,1,5000)
        with torch.no_grad():
            model(x)
        idx = np.array(buf_rows)
        if args.pooled:
            for s in stages:
                store[s][idx] = captured[s].mean(-1).float().cpu().numpy()
        else:
            # (b, D, T) -> (b, T, D)
            mm[idx] = captured[args.stage].transpose(1, 2).float().cpu().numpy().astype(np.float16)
        written += len(buf)
        buf, buf_rows = [], []

    for i, p in enumerate(plan):
        if p["record"] != cur_rec:
            cache = zr.windows(p["dat"])
            cur_rec = p["record"]
        buf.append(cache[p["window"]])
        buf_rows.append(i)
        if len(buf) >= args.batch:
            flush()
        if i % 500 == 0 and i:
            print(f"  {i}/{N}  {time.time()-t0:.0f}s", flush=True)
    flush()
    for h in hooks:
        h.remove()
    if written != N:
        raise AssertionError(f"wrote {written} rows, expected {N}")

    # ---- persist ---------------------------------------------------------
    if args.pooled:
        for s in stages:
            np.save(OUT / f"pooled_stage{s}{args.suffix}.npy", store[s])
        print("saved pooled stages " + ", ".join(map(str, stages)))
    else:
        mm.flush()
        del mm

    man = OUT / f"manifest{args.suffix}.json"
    if not man.exists():
        man.write_text(json.dumps(plan, indent=0))
        print(f"wrote {man.name} ({N} rows)")
    else:
        if json.loads(man.read_text()) != plan:
            raise AssertionError("window plan differs from existing manifest")
        print("manifest matches existing")
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
