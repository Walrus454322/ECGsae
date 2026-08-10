"""Stage 1: parse ptbdb .hea headers -> label manifest.

Reads headers directly out of the distribution zip (no extraction).
Writes data/records.csv and data/excluded_no_summary.txt.

Ground rules: unknown label value -> raise. No silent fallbacks.
"""
import argparse
import collections
import csv
import json
import re
import zipfile
from pathlib import Path

ZIP = Path.home() / "Downloads" / "ptb-diagnostic-ecg-database-1.0.0.zip"
ROOT = Path(__file__).resolve().parents[1]

# The full set of `Reason for admission` values present in ptbdb 1.0.0.
# Anything outside this set is a parse error, not a new class.
KNOWN_REASONS = {
    "Myocardial infarction",
    "Healthy control",
    "n/a",
    "Cardiomyopathy",
    "Bundle branch block",
    "Dysrhythmia",
    "Hypertrophy",
    "Valvular heart disease",
    "Myocarditis",
    "Stable angina",
    "Unstable angina",
    "Palpitation",
    "Heart failure (NYHA 2)",
    "Heart failure (NYHA 3)",
    "Heart failure (NYHA 4)",
}

# Concepts under study (section 1). Everything else is unlabelled SAE fuel.
CONCEPT = {"Healthy control": "HC", "Myocardial infarction": "MI"}
NO_SUMMARY = "n/a"

EXPECTED = {"records": 549, "subjects": 290, "HC": 52, "MI": 148, "no_summary": 22}


def parse_header(text):
    """Return (fields, comments) from a WFDB .hea file."""
    lines = text.splitlines()
    fields, comments = [], {}
    for line in lines:
        if line.startswith("#"):
            m = re.match(r"#\s*([^:]+):(.*)$", line)
            if m:
                comments[m.group(1).strip()] = m.group(2).strip()
        elif line.strip():
            fields.append(line)
    return fields, comments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ZIP)
    args = ap.parse_args()
    if not args.zip.exists():
        raise FileNotFoundError(f"ptbdb zip not found: {args.zip}")

    zf = zipfile.ZipFile(args.zip)
    heas = sorted(n for n in zf.namelist() if n.endswith(".hea"))

    rows = []
    for name in heas:
        parts = name.split("/")
        subject, record = parts[1], parts[2][:-4]
        fields, com = parse_header(zf.read(name).decode("latin-1"))

        # Record line: <name> <nsig> <fs> <nsamp>
        head = fields[0].split()
        nsig, fs, nsamp = int(head[1]), int(head[2]), int(head[3])

        # Signal lines follow; column 8 is the lead name.
        leads = [f.split()[8] for f in fields[1:1 + nsig]]
        if leads[0] != "i":
            raise ValueError(f"{record}: expected lead 'i' at index 0, got {leads[0]!r}")

        reason = com.get("Reason for admission")
        if reason is None:
            raise ValueError(f"{record}: no 'Reason for admission' field")
        if reason not in KNOWN_REASONS:
            raise ValueError(f"{record}: unknown reason {reason!r}")

        age, sex = com.get("age", "n/a"), com.get("sex", "n/a")
        rows.append(dict(
            subject=subject, record=record, dat=name[:-4] + ".dat",
            nsig=nsig, fs=fs, nsamp=nsamp, dur_s=round(nsamp / fs, 1),
            reason=reason,
            concept=CONCEPT.get(reason, ""),
            has_summary=int(reason != NO_SUMMARY),
            age=age if age.isdigit() else "",
            sex=sex if sex in ("male", "female") else "",
        ))

    # ---- reconcile against section 1 -------------------------------------
    subj_reason = {}
    for r in rows:
        prev = subj_reason.setdefault(r["subject"], r["reason"])
        if prev != r["reason"]:
            raise ValueError(f"{r['subject']}: conflicting reasons {prev!r} vs {r['reason']!r}")

    counts = collections.Counter(subj_reason.values())
    got = dict(
        records=len(rows), subjects=len(subj_reason),
        HC=counts["Healthy control"], MI=counts["Myocardial infarction"],
        no_summary=counts[NO_SUMMARY],
    )
    for k, v in EXPECTED.items():
        if got[k] != v:
            raise AssertionError(f"reconciliation failed: {k} expected {v}, got {got[k]}")

    # ---- write outputs ---------------------------------------------------
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    with open(out / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    excluded = sorted(s for s, r in subj_reason.items() if r == NO_SUMMARY)
    (out / "excluded_no_summary.txt").write_text("\n".join(excluded) + "\n")

    # ---- report ----------------------------------------------------------
    print(f"records={got['records']}  subjects={got['subjects']}  (reconciled vs section 1)\n")
    print("--- subject-level Reason for admission ---")
    for k, v in counts.most_common():
        tag = f"  -> {CONCEPT[k]}" if k in CONCEPT else ("  -> EXCLUDED (no summary)" if k == NO_SUMMARY else "  -> unlabelled SAE fuel")
        print(f"{v:5d}  {k:<26}{tag}")

    print(f"\n--- {len(excluded)} subjects excluded for no clinical summary ---")
    print(" ".join(excluded))

    print("\n--- demographics by concept (record level) ---")
    for c in ("HC", "MI"):
        sub = [r for r in rows if r["concept"] == c]
        ages = [int(r["age"]) for r in sub if r["age"]]
        sexes = collections.Counter(r["sex"] for r in sub)
        mean = sum(ages) / len(ages)
        med = sorted(ages)[len(ages) // 2]
        print(f"{c}: n_rec={len(sub):3d} n_subj={len({r['subject'] for r in sub}):3d}  "
              f"age mean={mean:.1f} median={med} range={min(ages)}-{max(ages)} (n={len(ages)})  "
              f"M/F={sexes['male']}/{sexes['female']} missing={sexes['']}")

    print("\n--- window budget (10s non-overlapping, cap 6/record) ---")
    tot = sum(min(6, r["nsamp"] // (10 * r["fs"])) for r in rows)
    uncapped = sum(r["nsamp"] // (10 * r["fs"]) for r in rows)
    print(f"windows capped={tot}  uncapped={uncapped}  "
          f"duration range={min(r['dur_s'] for r in rows)}-{max(r['dur_s'] for r in rows)}s")

    (out / "stage1_summary.json").write_text(json.dumps(
        dict(counts=got, excluded=excluded, windows_capped=tot, windows_uncapped=uncapped), indent=2))
    print(f"\nwrote {out/'records.csv'}, {out/'excluded_no_summary.txt'}, {out/'stage1_summary.json'}")


if __name__ == "__main__":
    main()
