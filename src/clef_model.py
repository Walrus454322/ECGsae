"""CLEF-Medium backbone loader.

The single highest-risk step in the project (section 10): the reference repo loads
with strict=False, so a wrong key prefix yields a silently random-initialised model
that still produces plausible AUROCs. Everything here is strict and asserted.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from net1d import Net1D  # noqa: E402

CKPT = Path.home() / "Downloads" / "clef_medium.ckpt"

# Section 0, confirmed against the checkpoint's own key shapes.
CLEF_MEDIUM = dict(
    in_channels=1, base_filters=64, ratio=1.0,
    filter_list=[64, 160, 160, 400, 400, 1024, 1024],
    m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
    kernel_size=16, stride=2, groups_width=16,
    n_classes=1, use_bn=False, use_do=False,
)
N_BACKBONE_PARAMS = 30_654_000

# (D, T) per stage for a (B, 1, 5000) input, from section 0.
EXPECTED_SHAPES = {
    0: (64, 1250), 1: (160, 625), 2: (160, 313), 3: (400, 157),
    4: (400, 79), 5: (1024, 40), 6: (1024, 20),
}


def build_clef_medium(ckpt_path=CKPT, verify=True):
    """Build Net1D, strictly load the CLEF-Medium weights, return eval-mode model."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    model = Net1D(**CLEF_MEDIUM)
    model.dense = nn.Identity()  # must precede the strict load; ckpt has no dense.*

    n = sum(p.numel() for p in model.parameters())
    if n != N_BACKBONE_PARAMS:
        raise AssertionError(f"param count {n:,} != expected {N_BACKBONE_PARAMS:,}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck

    prefix = "backbone."
    if not all(k.startswith(prefix) for k in sd):
        bad = [k for k in sd if not k.startswith(prefix)][:5]
        raise ValueError(f"unexpected keys without {prefix!r} prefix: {bad}")
    sd = {k[len(prefix):]: v for k, v in sd.items()}

    if verify:
        before = model.first_conv.conv.weight.detach().clone()

    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise AssertionError(f"missing={list(missing)} unexpected={list(unexpected)}")

    if verify:
        after = model.first_conv.conv.weight.detach()
        if torch.equal(before, after):
            raise AssertionError("first_conv unchanged after load -- weights did NOT load")

    model.eval()
    return model


def stage_hook(model, stage_idx):
    """Context manager capturing stage_list[stage_idx] output, pre-pooling (B, D, T)."""
    class _Hook:
        def __init__(self):
            self.out = None
            self._h = None

        def __enter__(self):
            def fn(_m, _i, o):
                self.out = o
            self._h = model.stage_list[stage_idx].register_forward_hook(fn)
            return self

        def __exit__(self, *a):
            self._h.remove()
            self.out = None
            return False
    return _Hook()
