"""Optional symmetric sampling view of verified A-v2 anchors, no training."""
from collections import Counter, defaultdict
from math import isclose

from ..cp3_raw import check, digest
from .cp5_branches import jsonlines, records
from .cp5_sources import ROOT as V1
from .placements import freeze, read

ROOT = V1.parent / "a_v2"
SIGNS = ("minus", "plus")


def schedule(rows, metrics):
    start = metrics["align_start_ms"]
    fine = metrics["fine_start_ms"] - start
    descend = metrics["descend_start_ms"] - start
    check(0 <= fine < descend and fine % 200 == descend % 200 == 0
          and metrics["used_coarse"] == (fine > 0)
          and [r["ms"]-start for r in rows] == list(range(0, descend, 200))
          and all(r["phase"] == ("coarse" if r["ms"]-start < fine else "fine") for r in rows),
          "Missing or shifted alignment queries")
    return dict(first=rows[0]["phase"], to_fine_ms=fine, to_descend_ms=descend)


def proposal(anchors, groups, metrics):
    """Keep fixed original and center mass, redistribute only sign mass in each stage."""
    by_id = defaultdict(list)
    for i, a in enumerate(anchors):
        by_id[a["id"]].append(i)
    kept = {i: a["weight"] for i, a in enumerate(anchors) if a["variant"] == "original"}
    pairs, dropped, accepted = defaultdict(list), [], []
    for g in groups:
        left, right = (by_id[g[s]] for s in SIGNS)
        signatures = {}
        for s in SIGNS:
            rows = [anchors[i] for i in by_id[g[s]]]
            check(rows and all(a["variant"] == s and a["placement_id"] == g["placement_id"]
                               and a["radius_mm"] == g["radius_mm"] for a in rows), "Wrong sign family")
            signatures[s] = schedule(rows, metrics[g[s]])
        reasons = [key for key in signatures["minus"]
                   if signatures["minus"][key] != signatures["plus"][key]]
        if reasons:
            dropped.append(dict(g, reasons=reasons, schedules=signatures))
            continue
        accepted.append(g)
        center = by_id[g["center"]]
        check(center and all(anchors[i]["variant"] == "center" and
              anchors[i]["placement_id"] == g["placement_id"] for i in center), "Missing center")
        for i in center:
            kept[i] = anchors[i]["weight"]
        for i, j in zip(left, right, strict=True):
            a, b = anchors[i], anchors[j]
            check(a["stage"] == b["stage"] and a["ms"] == b["ms"] and a["fold"] == b["fold"]
                  and a["valid"] == b["valid"], "Asymmetric query")
            pairs[a["stage"]].append((i, j, (a["weight"]+b["weight"])/2))
    for stage, siblings in pairs.items():
        mass = sum(a["weight"] for a in anchors if a["stage"] == stage and a["variant"] != "original")
        fixed = sum(w for i, w in kept.items()
                    if anchors[i]["stage"] == stage and anchors[i]["variant"] == "center")
        scale = (mass-fixed) / (2 * sum(w for _, _, w in siblings))
        for i, j, w in siblings:
            check(i not in kept and j not in kept and scale > 0, "Duplicate pair or invalid mass")
            kept[i] = kept[j] = w*scale
    out, counts, weights = [], defaultdict(Counter), defaultdict(Counter)
    for i, w in sorted(kept.items()):
        a = anchors[i]
        stage, role = a["stage"], a["variant"]
        counts[stage][role] += 1
        weights[stage][role] += w
        out.append(dict(source_index=i, id=a["id"], index=a["index"], variant=role,
                        stage=stage, source_weight=a["weight"], proposal_weight=w))
    for stage in {a["stage"] for a in anchors}:
        c, w = counts[stage], weights[stage]
        check(c["minus"] == c["plus"] and isclose(w["minus"], w["plus"])
              and isclose(sum(w.values()), sum(a["weight"] for a in anchors if a["stage"] == stage)),
              "Unbalanced matched stage")
    return out, dict(rows=len(out), source_rows=len(anchors), episodes=len({r["id"] for r in out}),
                     groups=len(accepted), accepted=accepted, excluded=dropped,
                     stage_counts=counts, stage_weights=weights,
                     roles=Counter(r["variant"] for r in out))


def main():
    src, dst = ROOT/"dataset", ROOT/"matched"
    report, info = read(src/"verification.json"), read(src/"manifest.json")
    check(report["passed"] and not report["training_eligible"] and report["optimizer_steps"] == 0
          and report["manifest_sha256"] == digest(src/"manifest.json")
          and info["anchors_sha256"] == digest(src/"anchors.jsonl")
          and info["physical_sha256"] == digest(ROOT/"physical.jsonl"), "Changed source")
    metrics = {r["id"]: r["metrics"] for r in records(ROOT/"physical.jsonl")}
    rows, summary = proposal(records(src/"anchors.jsonl"), info["groups"], metrics)
    jsonlines(dst/"anchors.jsonl", rows)
    freeze(dst/"manifest.json", dict(summary, training_eligible=False, optimizer_steps=0,
           proposal="Fixed originals and retained centers, equal signed weights per matched query",
           code_sha256=digest(__file__), source_verification_sha256=digest(src/"verification.json"),
           source_anchors_sha256=info["anchors_sha256"], anchors_sha256=digest(dst/"anchors.jsonl")))
    print(len(rows), summary["groups"], summary["stage_counts"], summary["roles"])


if __name__ == "__main__":
    main()
