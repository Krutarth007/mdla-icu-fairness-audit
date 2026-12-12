"""Check that every file in results/ is byte-for-byte the file the analysis notebook wrote.

notebooks/01_mdla_icu_predeployment_audit.ipynb records a SHA-256 hash of each output file in
results/run_manifest.json. This script recomputes the hashes and compares them.

Usage, from the repository root:

    python tools/verify_results.py            # or: python tools/verify_results.py path/to/results

run_summary.txt is rewritten by the notebook's final cell, after the manifest is computed, so its
recorded hash is from an earlier draft of that file and is reported separately.
"""
import hashlib
import json
import pathlib
import sys

WRITTEN_AFTER_MANIFEST = {"run_summary.txt"}


def verify(results_dir="results"):
    root = pathlib.Path(results_dir)
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    ok, bad, missing, skipped = [], [], [], []
    for entry in manifest["files"]:
        rel = pathlib.PureWindowsPath(entry["file"]).as_posix()
        path = root / rel
        if rel in WRITTEN_AFTER_MANIFEST:
            skipped.append(rel)
        elif not path.is_file():
            missing.append(rel)
        elif hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]:
            ok.append(rel)
        else:
            bad.append(rel)
    return dict(manifest=manifest, ok=ok, bad=bad, missing=missing, skipped=skipped)


if __name__ == "__main__":
    r = verify(sys.argv[1] if len(sys.argv) > 1 else "results")
    m = r["manifest"]
    print(f"Run: {m['started']} to {m['finished']} ({m['minutes']:.0f} min), seed {m['seed']}")
    print("Versions: " + ", ".join(f"{k} {v}" for k, v in m["versions"].items() if k != "platform"))
    print(f"{len(r['ok'])} of {len(m['files'])} files match their recorded SHA-256")
    for k in ("bad", "missing"):
        for f in r[k]:
            print(f"  {k.upper()}: {f}")
    for f in r["skipped"]:
        print(f"  not checked: {f} (written after the manifest)")
    sys.exit(1 if r["bad"] or r["missing"] else 0)
