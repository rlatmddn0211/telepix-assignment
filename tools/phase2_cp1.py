"""Phase 2 CP1 dimensions and static reference views. Does not use ACT or a policy."""

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from telepix.build import MODEL
from telepix.phase2.compare import inspect_part, reference
from telepix.phase2.scene import PARTS, REFERENCE, hash_file
from telepix.phase2.views import overview, render_all


def write_json(path, values):
    path.write_text(
        json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=(*PARTS, REFERENCE),
        help="One part ID. If omitted, inspect all parts and the frame.",
    )
    parser.add_argument("--out", type=Path, help="Root for all parts or exact folder if --part is given")
    parser.add_argument("--publish", type=Path, help="Also copy comparison sheets and reports here")
    args = parser.parse_args()
    dest = args.out or Path("outputs/phase2/cp1")
    if args.part and not args.out:
        dest /= args.part
    # Keep the optional legacy CP2 viewer scene untouched.
    original = {fn: hash_file(fn) for fn in (MODEL, MODEL.with_name("cp2.xml")) if fn.exists()}
    check = reference()
    records = {}
    for name in [args.part] if args.part else (*PARTS, REFERENCE):
        folder = dest if args.part else dest / name
        folder.mkdir(parents=True, exist_ok=True)
        info, surface, scene = inspect_part(name, check["jaws"])
        records[name] = info
        render_all(folder, info, surface, scene)
        write_json(folder / "measurements.json", info)
        margin = min(info["centered"]["left_mm"], info["centered"]["right_mm"])
        print(f"{name}   {margin:+.3f} mm   {info['centered']['status']}   {folder}")
    for path, expected in original.items():
        if hash_file(path) != expected:
            raise RuntimeError(f"{path} changed during measurement")
    check["unchanged_model_sha256"] = {fn.name: val for fn, val in original.items()}
    write_json(dest / "reference.json", check)
    if not args.part:
        overview(dest, records, dest / "overview.png")
    if args.publish:
        targets = [Path("reference.json")]
        if not args.part:
            targets.append(Path("overview.png"))
        for name in records:
            rel = Path(".") if args.part else Path(name)
            targets.extend([rel / "measurements.json", rel / "comparison.png"])
        for file in targets:
            output = args.publish / file
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dest / file, output)


if __name__ == "__main__":
    main()
