"""Reassemble the submitted ACT inference checkpoint with Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "weights" / "MANIFEST.json"
DESTINATION = ROOT / "outputs" / "phase2" / "submission" / "policy.pt"
EXPECTED = "73e1f7c24e5f6c5cd8436561b997a61ff2028d35aff8274a4d941fa6fc20049a"
BLOCK = 1024 * 1024


def restore(manifest, destination):
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if (spec["format"] != "oresat-act-inference-v1" or spec["sha256"] != EXPECTED
            or len(spec["parts"]) != 5):
        raise ValueError("Unexpected policy manifest")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "policy.pt"
        total = hashlib.sha256()
        with stage.open("wb") as output:
            for i, part in enumerate(spec["parts"], 1):
                name = f"policy.pt.part{i:02d}"
                if part["name"] != name:
                    raise ValueError("Missing or out-of-order policy part")
                sha = hashlib.sha256()
                size = 0
                with (manifest.parent / name).open("rb") as source:
                    while chunk := source.read(BLOCK):
                        size += len(chunk)
                        sha.update(chunk)
                        total.update(chunk)
                        output.write(chunk)
                if size != part["bytes"] or sha.hexdigest() != part["sha256"]:
                    raise ValueError(f"Size or SHA-256 mismatch in {name}")
        if stage.stat().st_size != spec["bytes"] or total.hexdigest() != EXPECTED:
            raise ValueError("Size or SHA-256 mismatch in reassembled policy")
        # Make the complete file visible atomically. Never replace another checkpoint.
        try:
            destination.hardlink_to(stage)
        except FileExistsError:
            with destination.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() != EXPECTED:
                    raise ValueError(f"Different file at {destination}, choose another --out")
    return EXPECTED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args()
    try:
        sha = restore(args.manifest, args.out)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"Policy restore failed. {exc}\n")
    print(f"{sha}  {args.out}")


if __name__ == "__main__":
    main()
