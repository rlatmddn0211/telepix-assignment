"""Re-check the complete CP3 simulation bank without a policy or optimizer."""

import argparse
from pathlib import Path

from telepix.cp3_raw import check, digest, write_json
from telepix.phase2.collect import DEV, parallel, physics
from telepix.phase2.placements import COUNTS, ROOT, RESULTS, read
from telepix.phase2.replay import replay


def verify_one(job):
    root, eid = job
    r = replay(root, eid)
    return dict(id=eid, ms=r["elapsed_ms"], success=r["success"], failure=r["failure"],
                sha256=digest(root/"raw"/eid/"audit.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    root = args.root
    controls = read(root/"reports/controls_native.json")["episodes"]
    normal = read(root/"index/train50.json")
    dev = read(root/"index/dev_corrections.json")
    ids = normal + dev + [c["id"] for c in controls]
    check(len(normal)==50 and len(dev)==4 and len(set(ids))==len(ids)==75, "Incomplete bank")
    rows = parallel(verify_one, [(root, eid) for eid in ids], args.jobs)
    print(f"Exact native replay passed on {len(rows)} records", flush=True)
    for subset in (*COUNTS, DEV):
        physics(root, subset, args.jobs)
    write_json(root/"reports/replay.json", dict(passed=True, records=rows))
    write_json(args.out/"replay.json", dict(passed=True, records=rows))


if __name__ == "__main__":
    main()
