"""Tests for the gallery matcher (pipeline/gallery.py), the sort pieces (pipeline/autosort.py) and the X originals
(pipeline/upgrades.py). No GPU, no Drive: synthetic embeddings and temp folders.

    .venv/Scripts/python.exe -I tests/test_autosort.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline import autosort as A  # noqa: E402
from pipeline import gallery as G  # noqa: E402
from pipeline import refs, upgrades  # noqa: E402

RNG = np.random.default_rng(7)
MEMBERS = refs.MEMBERS
# One fixed direction per member, per model, plus a separate one for a stranger.
AXES = {m: (G.unit(RNG.normal(size=512)), G.unit(RNG.normal(size=512))) for m in MEMBERS + ("stranger",)}


def face_of(member, noise=0.6, width=300.0, flip_arc_to=None, rng=RNG):
    """A synthetic face: the member's direction plus noise, in both models. flip_arc_to makes ArcFace see someone else."""
    ada = G.unit(AXES[member][0] + noise * G.unit(rng.normal(size=512)))
    arc_m = flip_arc_to or member
    arc = G.unit(AXES[arc_m][1] + noise * G.unit(rng.normal(size=512)))
    return {"width_px": width, "ada_rgb": ada, "arc": arc, "sharpness": 200.0, "quality": 0.7,
            "pose": [0.0, 0.0, 0.0], "box": [0, 0, width, width], "mouth_state": "closed"}


def seed_gallery(n=12, shoots=4, noise=0.6, members=MEMBERS):
    g = G.Gallery()
    for m in members:
        for i in range(n):
            f = face_of(m, noise)
            shoot = 1577000000000000000 + hash((m, i % shoots)) % 10**12
            g.add(f"thread-{m.lower()}/{shoot}-{i}-x.jpg#0", m, G.SEED, f["ada_rgb"], f["arc"])
    return g


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.g = seed_gallery()
        self.cal = G.calibrate(self.g)

    def test_knn_scores_use_top_k_mean(self):
        g = G.Gallery()
        v = G.unit(np.ones(512))
        for i, s in enumerate([1.0, 0.9, 0.0]):
            w = G.unit(s * v + (1 - s) * G.unit(RNG.normal(size=512))) if s < 1 else v
            g.add(f"p/{i}.jpg#0", "Alpha", G.SEED, w, w)
        scores = G.knn_scores(g, "ada", v, k=2)
        sims = sorted((g.matrix("ada") @ v).tolist(), reverse=True)
        self.assertAlmostEqual(scores["Alpha"], (sims[0] + sims[1]) / 2, places=6)

    def test_clear_face_is_accepted(self):
        d = G.decide_face(face_of("Beta"), self.g, self.cal)
        self.assertEqual((d["status"], d["member"]), ("accept", "Beta"))

    def test_models_must_agree(self):
        d = G.decide_face(face_of("Beta", flip_arc_to="Epsilon"), self.g, self.cal)
        self.assertEqual(d["status"], "review")
        self.assertIn("disagree", d["reason"])

    def test_stranger_matches_none(self):
        d = G.decide_face(face_of("stranger"), self.g, self.cal)
        self.assertEqual(d["status"], "unknown")

    def test_tiny_face(self):
        self.assertEqual(G.decide_face(face_of("Beta", width=20), self.g, self.cal)["status"], "tiny")

    def test_known_negative_wins(self):
        g = seed_gallery()
        for _ in range(6):
            f = face_of("stranger", 0.4)
            g.add(f"vault/{RNG.integers(1e9)}.jpg#0", G.NOT_GROUP, G.CHARLES, f["ada_rgb"], f["arc"])
        d = G.decide_face(face_of("stranger", 0.4), g, G.calibrate(g))
        self.assertEqual(d["status"], "not-group")

    def test_post_prior_breaks_only_near_ties(self):
        # a face exactly between Beta and Epsilon: no clear winner, so the prior decides
        mix = G.unit(AXES["Beta"][0] + AXES["Epsilon"][0])
        mix_arc = G.unit(AXES["Beta"][1] + AXES["Epsilon"][1])
        face = {"width_px": 300.0, "ada_rgb": mix, "arc": mix_arc}
        self.assertEqual(G.decide_face(face, self.g, self.cal)["status"], "review")
        d = G.decide_face(face, self.g, self.cal, priors=[("Epsilon", "post")])
        self.assertEqual((d["status"], d["member"], d["prior"]), ("accept", "Epsilon", "post"))
        # a clear Beta face isn't pulled to Epsilon by the prior, and the photo is flagged instead
        rec = {"faces": [face_of("Beta")]}
        o = G.decide_photo(rec, self.g, self.cal, "thread-epsilon/x.jpg", post_member="Epsilon")
        self.assertEqual(o["photo"], "review")
        self.assertIn("post says Epsilon", o["reason"])

    def test_auto_face_never_replaces_charles(self):
        g = G.Gallery()
        f = face_of("Alpha")
        g.add("v/a.jpg#0", "Alpha", G.CHARLES, f["ada_rgb"], f["arc"])
        self.assertFalse(g.add("v/a.jpg#0", "Beta", G.AUTO, f["ada_rgb"], f["arc"]))
        self.assertEqual(g.labels[0], "Alpha")
        self.assertTrue(g.add("v/a.jpg#0", "Beta", G.CHARLES, f["ada_rgb"], f["arc"]))

    def test_learning_bar_is_stricter_than_accept(self):
        for m in ("ada", "arc"):
            self.assertGreater(self.cal[m]["learn_floor"], self.cal[m]["floor"])
            self.assertGreaterEqual(self.cal[m]["learn_margin"], self.cal[m]["margin"])

    def test_gallery_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.npz"
            self.g.save(path)
            g2 = G.Gallery.load(path)
            self.assertEqual(g2.keys, self.g.keys)
            self.assertTrue(np.allclose(g2.matrix("arc"), self.g.matrix("arc"), atol=1e-6))


class CalibrationTests(unittest.TestCase):
    def test_group_of(self):
        self.assertEqual(G.group_of("thread-alpha/1000000000000000491-1000000000000000608-a.jpg#2"), "1000000000000000491")
        self.assertEqual(G.group_of("gamma-folder/12.jpg#0"), "gamma-folder/12.jpg")

    def test_floor_is_cross_member_line(self):
        g = seed_gallery()
        cal = G.calibrate(g)
        rows = G.own_and_other(g.subset(sources=G.TRUSTED), "ada")
        self.assertAlmostEqual(cal["ada"]["floor"], round(max(r["other"] for r in rows) + G.CROSS_BUFFER, 4), places=4)
        self.assertEqual(cal["ada"]["margin"], G.MARGIN_FIXED)

    def test_auto_faces_dont_move_calibration(self):
        g = seed_gallery()
        before = G.calibrate(g)
        f = face_of("Beta", 0.2)
        g.add("vault/z.jpg#0", "Epsilon", G.AUTO, f["ada_rgb"], f["arc"])   # a wrong auto face
        self.assertEqual(G.calibrate(g)["ada"]["floor"], before["ada"]["floor"])

    def test_own_shoot_left_out(self):
        g = G.Gallery()
        f = face_of("Alpha", 0.05)
        for i in range(3):   # three near-identical frames from one shoot
            g.add(f"thread-alpha/1577000000000000001-{i}-a.jpg#0", "Alpha", G.SEED, f["ada_rgb"], f["arc"])
        for i in range(3):
            h = face_of("Alpha")
            g.add(f"thread-alpha/15770000000000000{10 + i}-{i}-b.jpg#0", "Alpha", G.SEED, h["ada_rgb"], h["arc"])
        h = face_of("Beta")
        g.add("thread-beta/1577000000000000099-0-c.jpg#0", "Beta", G.SEED, h["ada_rgb"], h["arc"])
        rows = {r["key"]: r for r in G.own_and_other(g, "ada", k=2)}
        # the burst frame's own score comes from the other shoots, not its twins
        self.assertLess(rows["thread-alpha/1577000000000000001-0-a.jpg#0"]["own"], 0.9)

    def test_held_out_reports_both_rules(self):
        h = G.held_out(seed_gallery(), seeds=(0, 1))
        for rule in ("new", "old"):
            t = h[rule]
            self.assertEqual(t["right"] + t["wrong"] + t["review"] + t["missed"], t["faces"])
        self.assertEqual(h["new"]["wrong"], 0)
        self.assertIn("seed", h["by_source"])

    def test_member_left_out_has_no_false_accepts_on_clean_data(self):
        out = G.member_left_out(seed_gallery())
        self.assertEqual(set(out), set(MEMBERS))
        self.assertEqual(sum(v["new_false_accepts"] for v in out.values()), 0)

    def test_held_out_split_hides_whole_shoots(self):
        labels = ["Alpha"] * 10 + ["Beta"] * 10
        groups = [f"s{i // 2}" for i in range(20)]
        hide = G.held_out_split(labels, 0.2, 0, groups)
        for i in hide:
            mate = i + 1 if i % 2 == 0 else i - 1
            self.assertIn(mate, hide)


class CharlesFaceTests(unittest.TestCase):
    def setUp(self):
        self.base = seed_gallery()

    def test_picks_the_face_ranked_as_her(self):
        rec = {"faces": [face_of("Gamma", width=400), face_of("Alpha", width=380)]}
        cf = A.charles_face(rec, "Alpha", self.base)
        self.assertEqual((cf["face_index"], cf["joins"]), (1, True))

    def test_no_face_ranked_as_her_does_not_join(self):
        rec = {"faces": [face_of("Gamma", width=400), face_of("Delta", width=380)]}
        cf = A.charles_face(rec, "Epsilon", self.base)
        self.assertFalse(cf["joins"])

    def test_small_or_missing_face(self):
        self.assertFalse(A.charles_face({"faces": []}, "Beta", self.base)["joins"])
        self.assertFalse(A.charles_face({"faces": [face_of("Beta", width=30)]}, "Beta", self.base)["joins"])

    def test_not_group_takes_largest_face(self):
        rec = {"faces": [face_of("stranger", width=100), face_of("stranger", width=500)]}
        cf = A.charles_face(rec, A.NOT_GROUP, self.base)
        self.assertEqual((cf["face_index"], cf["joins"]), (1, True))

    def test_add_charles(self):
        g = seed_gallery()
        rec = {"faces": [face_of("Alpha")]}
        labels = {"labels": {"1-2-a.jpg": {"label": "Alpha", "joins": True, "face_index": 0, "post": "thread-community-archive",
                                           "inbox_path": "/in/1-2-a.jpg"},
                             "1-3-b.jpg": {"label": "skip", "joins": False, "face_index": None,
                                           "post": "thread-community-archive", "inbox_path": "/in/1-3-b.jpg"}}}
        added = A.add_charles(g, labels, {"/in/1-2-a.jpg": rec})
        self.assertEqual(added, ["thread-community-archive/1-2-a.jpg#0"])
        self.assertEqual(g.sources[-1], G.CHARLES)


class RoleTests(unittest.TestCase):
    def test_reference_and_target(self):
        face = face_of("Alpha", width=400)
        r = A.roles(face, {"scale": 1.0}, "thread-community-archive", {"damage_class": "D"}, "other")
        self.assertEqual((r["reference"], r["target"]), (True, False))
        self.assertEqual(A.role_name(r), "reference")
        r = A.roles(face, {"scale": 1.0}, "thread-community-archive", {"damage_class": "C"}, "other")
        self.assertEqual(A.role_name(r), "both")

    def test_target_face_size_reads_the_full_file(self):
        face = face_of("Alpha", width=300)   # 300 px at a 0.5 scale is 600 px in the file: not small
        r = A.roles(face, {"scale": 0.5}, "thread-community-archive", {"damage_class": "D"}, "other")
        self.assertNotIn("small face", r["target_reason"])
        r = A.roles(face_of("Alpha", width=200), {"scale": 1.0}, "thread-community-archive", {"damage_class": "D"}, "other")
        self.assertIn("small face", r["target_reason"])
        self.assertFalse(r["reference"])

    def test_images_to_upscale_never_reference(self):
        r = A.roles(face_of("Alpha", width=600), {"scale": 1.0}, "thread-images-to-upscale", {"damage_class": "D"}, "other")
        self.assertEqual(A.role_name(r), "target")

    def test_no_face(self):
        r = A.roles(None, {}, "thread-community-archive", {"damage_class": "D"}, "other")
        self.assertEqual(A.role_name(r), "matched")


class ListingTests(unittest.TestCase):
    def test_caption_members(self):
        self.assertEqual(A.caption_members({"message_text": "Gamma and alpha at the airport"}, "x.jpg"), ["Gamma", "Alpha"])
        self.assertEqual(A.caption_members(None, "Gamma_Christmas_4K.jpg"), ["Gamma"])
        self.assertEqual(A.caption_members({"message_text": "Australia trip"}, "x.jpg"), [])

    def test_measure_columns_rename_sharpness(self):
        row = {"file_name": "a.jpg", "sharpness": "12.5", "damage_class": "C", "bpp": "1.2"}
        out = A.measure_columns(row)
        self.assertEqual(out["frame_sharpness"], "12.5")
        self.assertNotIn("sharpness", out)
        self.assertEqual(out["damage_class"], "C")


class UpgradeTests(unittest.TestCase):
    def test_load_and_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)
            xo = upgrades.x_orig_dir(drive)
            xo.mkdir(parents=True)
            inbox_rel = "inbox/discord/x/thread-community-archive/2026-12/1-2-HOE.jpg"
            (xo / "1-2-HOE.orig.jpg").write_bytes(b"orig")
            (xo / "1-2-HOE.orig.jpg.json").write_text(json.dumps({
                "inbox_file": inbox_rel, "saved": "1-2-HOE.orig.jpg", "verdict": "upgrade: bigger",
                "media_id": "HOE", "old_bytes": 100, "new_bytes": 1400}))
            (xo / "9-9-ZZZ.orig.jpg.json").write_text(json.dumps({   # saved file missing: skipped
                "inbox_file": "inbox/z.jpg", "saved": "9-9-ZZZ.orig.jpg", "verdict": "upgrade: bigger"}))
            ups = upgrades.load_upgrades(drive)
            self.assertEqual(list(ups), [str(drive.joinpath(*inbox_rel.split("/")))])
            self.assertFalse(upgrades.report_ready(drive))
            n = upgrades.write_real_pairs(ups, drive / "_index" / "real_pairs.csv")
            self.assertEqual(n, 1)
            with open(drive / "_index" / "real_pairs.csv", newline="") as fh:
                row = next(csv.DictReader(fh))
            self.assertEqual(row["data_ratio"], "14.00")
            item = {"path": list(ups)[0], "name": "1-2-HOE.jpg"}
            self.assertEqual(A.working_file(item, ups), (str(xo / "1-2-HOE.orig.jpg"), None))
            self.assertEqual(A.working_file({"path": "/other.jpg"}, ups), ("/other.jpg", A.CAP_EDGE))


class ApplyReviewTests(unittest.TestCase):
    """The apply steps on a temp Drive: labels, model_guess written once, copies, csv, and a rerun."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.drive = Path(self.tmp.name)
        self.review = self.drive / "review"
        for folder in A.FOLDERS:
            (self.review / folder).mkdir(parents=True)
        self.inbox = self.drive / "inbox" / "thread-community-archive"
        self.inbox.mkdir(parents=True)
        self.base = seed_gallery()
        self.rule = G.old_rule_calibrate(self.base)
        self.items = {}
        self.recs = {}
        for name, who in (("1577100000000000001-1-a.jpg", "Alpha"), ("1577100000000000002-2-b.jpg", "stranger"),
                          ("1577100000000000003-3-c.jpg", "Beta")):
            p = self.inbox / name
            p.write_bytes(b"x" * 10)
            self.items[name] = {"post": "thread-community-archive", "name": name, "path": str(p), "sidecar": None,
                                "message_id": name.split("-")[0], "caption_members": [], "post_member": None,
                                "key": f"thread-community-archive/{name}"}
            self.recs[str(p)] = {"faces": [face_of(who, width=400)], "scale": 1.0}
        (self.review / "Alpha" / "1577100000000000001-1-a.jpg").write_bytes(b"x" * 10)
        (self.review / A.NOT_GROUP / "1577100000000000002-2-b.jpg").write_bytes(b"x" * 10)
        (self.review / "1577100000000000003-3-c.jpg").write_bytes(b"x" * 10)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_and_record(self):
        filed, loose = A.scan_review(self.review)
        self.assertEqual(filed, {"1577100000000000001-1-a.jpg": "Alpha", "1577100000000000002-2-b.jpg": A.NOT_GROUP})
        self.assertEqual(loose, ["1577100000000000003-3-c.jpg"])
        labels = {"labels": {}}
        changes = A.record_labels(labels, filed, self.items, self.recs, self.rule)
        self.assertEqual(len(changes), 2)
        lab = labels["labels"]["1577100000000000001-1-a.jpg"]
        self.assertEqual(lab["label"], "Alpha")
        self.assertEqual(lab["model_guess"], "Alpha")
        guess = dict(lab)
        # a rerun changes nothing, and a later move keeps the first guess
        self.assertEqual(A.record_labels(labels, filed, self.items, self.recs, self.rule), [])
        self.recs[self.items["1577100000000000001-1-a.jpg"]["path"]] = {"faces": [face_of("Beta", width=400)]}
        A.record_labels(labels, {"1577100000000000001-1-a.jpg": "Beta"}, self.items, self.recs, self.rule)
        lab = labels["labels"]["1577100000000000001-1-a.jpg"]
        self.assertEqual((lab["label"], lab["model_guess"], lab["moved_from"]), ("Beta", guess["model_guess"], "Alpha"))

    def test_place_alpha_and_not_group(self):
        filed, _ = A.scan_review(self.review)
        labels = {"labels": {}}
        A.record_labels(labels, filed, self.items, self.recs, self.rule)
        cal = G.calibrate(self.base)
        rows = []
        for name, lab in labels["labels"].items():
            it = self.items[name]
            res = A.place_label(it, lab, self.recs[it["path"]], it["path"], {}, {"damage_class": "C"}, self.base,
                                self.base, cal, self.drive, refs_dir=self.drive / "refs")
            rows.append(res["row"])
        alpha = labels["labels"]["1577100000000000001-1-a.jpg"]
        self.assertTrue(alpha["joins"])
        self.assertTrue((self.drive / "Alpha" / "references" / "1577100000000000001-1-a.jpg").is_file())
        self.assertTrue((self.drive / "Alpha" / "targets" / "1577100000000000001-1-a.jpg").is_file())
        A.upsert_csv_rows(self.drive / "_index" / "photos.csv", rows)
        A.upsert_csv_rows(self.drive / "_index" / "photos.csv", rows)   # rerun: same rows, no duplicates
        got = A.read_csv_rows(self.drive / "_index" / "photos.csv")
        self.assertEqual(len(got), 2)
        by = {Path(r["inbox_path"]).name: r for r in got}
        self.assertEqual(by["1577100000000000001-1-a.jpg"]["role"], "both")
        self.assertEqual(by["1577100000000000001-1-a.jpg"]["members"], "Alpha:charles")
        self.assertEqual(by["1577100000000000002-2-b.jpg"]["role"], "not-group")
        self.assertTrue(by["1577100000000000001-1-a.jpg"]["model_guess"].startswith("Alpha:"))

    def test_filed_member_photo_always_lands_in_her_folder(self):
        it = self.items["1577100000000000003-3-c.jpg"]
        lab = {"label": "Beta", "folder": "Beta", "model_guess": "Beta", "model_score": 0.6}
        rec = {"faces": [dict(face_of("Beta", width=400), quality=0.1)], "scale": 1.0}   # weak eDifFIQA: no reference
        res = A.place_label(it, lab, rec, it["path"], {}, {"damage_class": "D"}, self.base, self.base,
                            G.calibrate(self.base), self.drive, refs_dir=self.drive / "refs")
        self.assertEqual(res["role"], "target")
        self.assertIn("filed by Charles", res["row"]["role_reason"])
        self.assertTrue((self.drive / "Beta" / "targets" / "1577100000000000003-3-c.jpg").is_file())

    def test_charles_call_removes_a_copy_in_another_members_folder(self):
        it = self.items["1577100000000000003-3-c.jpg"]
        wrong = self.drive / "Epsilon" / "references" / it["name"]
        wrong.parent.mkdir(parents=True)
        wrong.write_bytes(b"x")
        lab = {"label": "Beta", "folder": "Beta", "model_guess": "Epsilon", "model_score": 0.5}
        res = A.place_label(it, lab, self.recs[it["path"]], it["path"], {}, {"damage_class": "D"}, self.base, self.base,
                            G.calibrate(self.base), self.drive, refs_dir=self.drive / "refs")
        self.assertFalse(wrong.exists())
        self.assertTrue(any(c[0] == "removed from" and c[1] == "Epsilon" for c in res["copies"]))

    def test_measure_csv_after_a_sync_clash(self):
        idx = self.drive / "_index"
        idx.mkdir()
        (idx / "measure (1).csv").write_text("file_name,damage_class\na.jpg,C\n")
        self.assertEqual(A.measure_csv(idx).name, "measure (1).csv")
        self.assertEqual(A.read_measure(A.measure_csv(idx))["a.jpg"]["damage_class"], "C")
        (idx / "measure.csv").write_text("file_name,damage_class\na.jpg,D\n")
        self.assertEqual(A.measure_csv(idx).name, "measure.csv")

    def test_copy_file_replaces_only_when_asked(self):
        src = self.drive / "src.jpg"
        src.write_bytes(b"bigger original")
        dst = self.drive / "out" / "a.jpg"
        self.assertEqual(A.copy_file(src, dst), "copied")
        dst.write_bytes(b"old")
        self.assertEqual(A.copy_file(src, dst), "kept")
        self.assertEqual(A.copy_file(src, dst, replace=True), "replaced")
        self.assertEqual(A.copy_file(src, dst, replace=True), "kept")

    def test_charles_summary(self):
        labels = {"labels": {"a": {"folder": "Alpha", "label": "Alpha", "model_guess": "Alpha"},
                             "b": {"folder": "Alpha", "label": "Alpha", "model_guess": "Gamma"},
                             "c": {"folder": "Beta", "label": "Beta", "model_guess": None},
                             "d": {"folder": A.NOT_GROUP, "label": A.NOT_GROUP, "model_guess": "Epsilon"}}}
        text = "\n".join(A.charles_summary(labels))
        self.assertIn("on 1 of 2 member photos", text)
        self.assertIn("1 more had no face", text)


if __name__ == "__main__":
    unittest.main()
