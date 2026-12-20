"""Symmetry and integrity of the optional sampling view."""
import unittest

from telepix.phase2.cp5_a_matched import ROOT, digest, proposal, read, records, schedule


def sample(name, role, radius, phase, ms, weight):
    return dict(id=name, variant=role, radius_mm=radius, stage="A3a" if phase=="coarse" else "A3b",
                phase=phase, ms=ms, weight=weight, index=ms//50, valid=20, fold=1, placement_id="p")


class MatchedTests(unittest.TestCase):
    def test_fine_boundary_and_truncated_pair(self):
        rows = [sample("a", "plus", 1, "coarse", 800, .1), sample("a", "plus", 1, "fine", 1000, .1)]
        timing = dict(align_start_ms=800, fine_start_ms=1000, descend_start_ms=1200, used_coarse=True)
        self.assertEqual(schedule(rows, timing)["to_fine_ms"], 200)
        with self.assertRaisesRegex(ValueError, "shifted"):
            schedule(rows[:1], timing)

    def test_same_first_phase_different_duration(self):
        anchors = [sample("o", "original", 0, "fine", 0, .3), sample("c", "center", 0, "fine", 0, .1)]
        timing = dict(align_start_ms=0, fine_start_ms=0, descend_start_ms=200, used_coarse=False)
        groups, metrics = [], {}
        for i in (1, 2):
            g = dict(original="o", center="c", radius_mm=i, placement_id="p")
            for sign, w in (("minus", .1), ("plus", .15)):
                g[sign] = name = sign+str(i)
                anchors.append(sample(name, sign, i, "fine", 0, w))
                metrics[name] = timing
            groups.append(g)
        anchors.append(sample("plus2", "plus", 2, "fine", 200, .1))
        metrics["plus2"] = dict(timing, descend_start_ms=400)
        out, report = proposal(anchors, groups, metrics)
        self.assertEqual(report["groups"], 1)
        self.assertEqual(report["excluded"][0]["reasons"], ["to_descend_ms"])
        self.assertEqual(len(out), 4)
        self.assertAlmostEqual(out[0]["proposal_weight"], .3)
        self.assertAlmostEqual(out[1]["proposal_weight"], .1)
        self.assertAlmostEqual(out[2]["proposal_weight"], .3)
        self.assertEqual(out[2]["proposal_weight"], out[3]["proposal_weight"])

    @unittest.skipUnless((ROOT/"matched/manifest.json").is_file(), "Requires full local diagnostics")
    def test_preserve_original_and_pair_counts(self):
        matched = ROOT/"matched"
        manifest = read(matched/"manifest.json")
        self.assertEqual(digest(matched/"anchors.jsonl"), manifest["anchors_sha256"])
        self.assertFalse(manifest["training_eligible"])
        self.assertEqual(manifest["optimizer_steps"], 0)
        source = records(ROOT/"dataset/anchors.jsonl")
        rows = records(matched/"anchors.jsonl")
        self.assertEqual(len(set(a["source_index"] for a in rows)), len(rows))
        self.assertEqual([i for i,a in enumerate(source) if a["variant"] == "original"],
                         [a["source_index"] for a in rows if a["variant"] == "original"])
        for r in rows:
            a = source[r["source_index"]]
            self.assertEqual((r["id"], r["index"]), (a["id"], a["index"]))
            if a["variant"] == "original":
                self.assertEqual(r["proposal_weight"], a["weight"])
        self.assertEqual((manifest["groups"], len(manifest["excluded"])), (99, 10))
        ids = {a["id"] for a in rows}
        for pair in manifest["excluded"]:
            self.assertEqual(pair["radius_mm"], 4)
            self.assertIn("first", pair["reasons"])
            self.assertFalse(ids.intersection((pair["minus"], pair["plus"])))
        for stage in ("A3a", "A3b"):
            for key in ("stage_counts", "stage_weights"):
                sides = manifest[key][stage]
                self.assertAlmostEqual(sides["plus"], sides["minus"])


if __name__ == "__main__":
    unittest.main()
