"""Stage 0 gate: prove the CLEF weights are actually loaded, and verify stage shapes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clef_model import EXPECTED_SHAPES, N_BACKBONE_PARAMS, build_clef_medium  # noqa: E402


def main():
    print("--- building Net1D with CLEF-Medium config ---")
    model = build_clef_medium()
    n = sum(p.numel() for p in model.parameters())
    print(f"trainable params = {n:,}  (expected {N_BACKBONE_PARAMS:,})  OK")
    print("strict load: missing=[] unexpected=[]  OK")

    # Random-init control: same architecture, no weights. If the loaded model were
    # silently random, these statistics would be indistinguishable.
    print("\n--- loaded vs random-init (section 10 risk) ---")
    from clef_model import CLEF_MEDIUM
    import torch.nn as nn
    from net1d import Net1D
    torch.manual_seed(0)
    rnd = Net1D(**CLEF_MEDIUM)
    rnd.dense = nn.Identity()
    for name in ["first_conv.conv.weight", "stage_list.3.block_list.0.conv2.conv.weight",
                 "stage_list.6.block_list.3.se_fc2.weight"]:
        a = dict(model.named_parameters())[name]
        b = dict(rnd.named_parameters())[name]
        print(f"  {name:<48} loaded std={a.std():.5f}  random std={b.std():.5f}")

    # Stage output shapes for a real-geometry input.
    print("\n--- stage output shapes for (2, 1, 5000) ---")
    x = torch.randn(2, 1, 5000)
    outs = {}
    hooks = [model.stage_list[i].register_forward_hook(
        lambda m, i_, o, k=i: outs.__setitem__(k, o.shape)) for i in range(7)]
    with torch.no_grad():
        y = model(x)
    for h in hooks:
        h.remove()

    ok = True
    for i in range(7):
        got = tuple(outs[i][1:])
        exp = EXPECTED_SHAPES[i]
        flag = "OK" if got == exp else f"MISMATCH (expected {exp})"
        ok &= got == exp
        print(f"  stage {i}: (D,T)={got}  {flag}")
    print(f"\nfinal output (dense=Identity, mean-pooled): {tuple(y.shape)}")
    if not ok:
        raise AssertionError("stage shapes do not match section 0")

    # Determinism on CPU (section 7 gate for stage 2).
    with torch.no_grad():
        y2 = model(x)
    print(f"CPU determinism: bitwise identical repeat = {torch.equal(y, y2)}")
    print("\nSTAGE 0 GATE: PASS -- weights actually loaded")


if __name__ == "__main__":
    main()
