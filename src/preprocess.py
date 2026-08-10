"""ptbdb lead-i preprocessing, streamed from the distribution zip.

Chain (section 0, ECGFounder lineage -- ASSUMPTION, CLEF's own dataloader is
unavailable because the HF repo is gated and the checkpoint carries no
hyper_parameters). Validated downstream by the stage-3 AUROC>0.90 gate.

    50 Hz notch -> 0.67-40 Hz bandpass -> median baseline removal
    -> window -> resample 10000->5000 -> z-score

Filtering is applied to the whole record before windowing so window boundaries
carry no filter edge artefacts.
"""
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

ZIP = Path.home() / "Downloads" / "ptb-diagnostic-ecg-database-1.0.0.zip"

FS = 1000            # ptbdb native
WIN_S = 10           # window length, seconds
TARGET_LEN = 5000    # 10 s @ 500 Hz, CLEF's input geometry
MAX_WIN = 6          # section 3 cap
NOTCH_HZ, NOTCH_Q = 50.0, 30.0
BAND = (0.67, 40.0)
BAND_ORDER = 4
MEDIAN_MS = (200, 600)  # two-stage baseline estimate


def _filters(fs):
    bn, an = iirnotch(NOTCH_HZ, NOTCH_Q, fs)
    bb, ab = butter(BAND_ORDER, [BAND[0] / (fs / 2), BAND[1] / (fs / 2)], btype="bandpass")
    return (bn, an), (bb, ab)


def preprocess_record(sig, fs=FS):
    """(n_samples,) raw lead i -> filtered, baseline-removed signal at native fs."""
    (bn, an), (bb, ab) = _filters(fs)
    x = filtfilt(bn, an, sig)
    x = filtfilt(bb, ab, x)
    # Two-stage median baseline estimate, subtracted.
    k1 = int(MEDIAN_MS[0] * fs / 1000) | 1
    k2 = int(MEDIAN_MS[1] * fs / 1000) | 1
    base = median_filter(median_filter(x, size=k1, mode="nearest"), size=k2, mode="nearest")
    return x - base


def window_record(x, fs=FS, max_win=MAX_WIN):
    """Filtered signal -> (n_win, 5000) float32, resampled and z-scored per window."""
    n = fs * WIN_S
    n_win = min(max_win, len(x) // n)
    if n_win == 0:
        raise ValueError(f"record shorter than one {WIN_S}s window: {len(x)} samples")
    out = np.empty((n_win, TARGET_LEN), dtype=np.float32)
    for i in range(n_win):
        w = x[i * n:(i + 1) * n]
        w = resample_poly(w, TARGET_LEN, n)  # 10000 -> 5000, anti-aliased
        sd = w.std()
        if sd < 1e-8:
            raise ValueError(f"flat window {i}: std={sd:.3g}")
        out[i] = (w - w.mean()) / sd
    return out


class ZipReader:
    """Reads one record at a time out of the zip; never extracts the archive."""

    def __init__(self, zip_path=ZIP):
        self.zf = zipfile.ZipFile(zip_path)

    def read_lead_i(self, dat_member):
        """dat_member: 'ptb-.../patientNNN/sXXXX.dat' -> (n_samples,) float64 lead i."""
        hea_member = dat_member[:-4] + ".hea"
        stem = Path(dat_member).stem
        with tempfile.TemporaryDirectory() as td:
            for m in (hea_member, dat_member):
                (Path(td) / Path(m).name).write_bytes(self.zf.read(m))
            rec = wfdb.rdrecord(str(Path(td) / stem), channels=[0])
        if rec.fs != FS:
            raise ValueError(f"{stem}: fs={rec.fs}, expected {FS}")
        if rec.sig_name[0] != "i":
            raise ValueError(f"{stem}: channel 0 is {rec.sig_name[0]!r}, expected 'i'")
        sig = rec.p_signal[:, 0].astype(np.float64)
        if not np.isfinite(sig).all():
            raise ValueError(f"{stem}: non-finite samples in lead i")
        return sig

    def windows(self, dat_member):
        return window_record(preprocess_record(self.read_lead_i(dat_member)))
