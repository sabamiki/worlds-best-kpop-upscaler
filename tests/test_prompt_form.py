"""The prompt form (pipeline/prompt_form.py): the template for each tile kind, the faithfulness gates, determinism, the token
limit, the mask-to-holds step and the tagger's flow with a canned asker. No model is loaded and nothing under data\\ is needed
(the cached-form checks skip themselves when the files aren't there). Run: python -I tests\\test_prompt_form.py"""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import prompt_form as PF  # noqa: E402
from pipeline.prompt_form import Hardware, Holds, Item, PhotoForm, Tie, tile_prompt  # noqa: E402

HARDWARE_WORDS = re.compile(r"\b(studs?|rivets?|buttons?|zips?|zippers?|buckles?|clasps?)\b")


def swim_form(studs: bool = True, knotted: bool = True) -> PhotoForm:
    """A swimsuit photo: wet long dark hair, a black swimsuit top with studs, matching bottoms with string ties."""
    f = PhotoForm(photo="fixture-swim")
    f.skin.person, f.skin.tone, f.skin.smoothness = "young woman", "light", "smooth"
    f.hair.color, f.hair.length, f.hair.wetness, f.hair.lies = "black", "long", "wet", "straight"
    f.scene.lighting, f.scene.place = "bright sunlight", "outdoors"
    f.scene.behind = ["a pale blue sea", "white clouds"]
    hw = Hardware(kind="studs", visible=studs, p_yes=0.9 if studs else 0.2, size="small", shape="round",
                  shine="polished", color="silver", material="metal")
    f.items = [
        Item(name="bikini top", kind="top", color="black", material="swimsuit fabric", surface="smooth",
             finish="faint sheen", edges="gathered ruched elastic", hardware=[hw]),
        Item(name="bikini bottoms", kind="bottoms", color="black", material="swimsuit fabric", surface="smooth",
             finish="faint sheen", edges="gathered ruched elastic", hardware=[hw],
             ties=Tie(type="thin round string ties", where="at the hip", knotted=knotted, p_knot=0.8)),
        Item(name="shorts", kind="shorts", color="blue", material="denim", surface="coarse woven", finish="matte",
             edges="plain hem"),
    ]
    return f


def xmas_form() -> PhotoForm:
    """A Christmas photo: a velvet top with a button, a fur-trimmed hat, a microphone."""
    f = PhotoForm(photo="fixture-xmas")
    f.skin.person, f.skin.smoothness = "young woman", "smooth"
    f.hair.color, f.hair.length, f.hair.wetness, f.hair.lies = "black", "long", "dry", "wavy"
    f.scene.lighting, f.scene.place = "stage lighting", "on a stage"
    f.scene.behind = ["a blue stage backdrop"]
    f.items = [
        Item(name="santa hat", kind="hat", color="red", material="velvet", surface="plush", finish="faint sheen",
             edges="fur trim"),
        Item(name="top", kind="top", color="red", material="velvet", surface="plush", finish="faint sheen",
             hardware=[Hardware(kind="buttons", visible=True, p_yes=0.8, size="small", shape="round", shine="polished",
                                color="silver", material="metal")]),
        Item(name="microphone", kind="microphone", color="white", material="plastic"),
    ]
    return f


class TemplateKinds(unittest.TestCase):
    def setUp(self):
        self.f = swim_form()

    BAR_WORDS = "natural skin texture with very fine pores and faint peach fuzz"
    BAR_SHOULDER = "restore a high quality photo of a young woman's shoulder, " + BAR_WORDS
    APPROVED_HAND = "restore a high quality photo of a young woman's hand, smooth youthful skin, natural skin texture"

    def test_skin_names_its_body_part_and_ends_with_the_bars_words(self):
        """Charles, 2026-12-09, on the five Christmas pictures drawn with this wording: "this is good. will be the new bar
        from now on. let's make it part of the workflow." Before that every skin tile said "a person's skin"."""
        for part in PF.PARTS:
            if part != "hand":
                self.assertEqual(tile_prompt(Holds(skin={part: 0.9}), self.f),
                                 f"restore a high quality photo of a young woman's {part}, {self.BAR_WORDS}", part)
        self.assertEqual(tile_prompt(Holds(skin={"shoulder": 0.9}), self.f), self.BAR_SHOULDER)
        self.assertEqual(PF.skin_prompt("shoulder"), self.BAR_SHOULDER)      # the skin-only plan builds the same string

    def test_a_skin_tile_names_its_largest_part_and_neck_and_chest_together(self):
        self.assertIn("a young woman's forearm,", tile_prompt(Holds(skin={"forearm": 0.4, "midriff": 0.3}), self.f))
        for holds in ({"neck": 0.4, "chest": 0.3}, {"chest": 0.4, "neck": 0.3}):
            self.assertIn("a young woman's neck and chest,", tile_prompt(Holds(skin=holds), self.f))
        self.assertIn("a young woman's chest,", tile_prompt(Holds(skin={"chest": 0.5, "shoulder": 0.3}), self.f))
        f = swim_form()
        f.skin.person = "woman"
        self.assertIn("a woman's midriff,", tile_prompt(Holds(skin={"midriff": 0.9}), f))

    def test_skin_tile_takes_no_background_hair_or_smoothness_words(self):
        f = swim_form()
        f.skin.smoothness = "finely textured"
        p = tile_prompt(Holds(skin={"shoulder": 0.7}, background=0.3, hair=0.1), f)
        self.assertEqual(p, self.BAR_SHOULDER)

    def test_skin_with_a_garment_beside_it_keeps_next_to(self):
        p = tile_prompt(Holds(skin={"midriff": 0.6}, items={"bikini top": 0.3}), self.f)
        self.assertEqual(p, f"restore a high quality photo of a young woman's midriff, next to a black bikini top, {self.BAR_WORDS}")
        p = tile_prompt(Holds(items={"bikini bottoms": 0.6}, skin={"midriff": 0.3}), self.f)
        self.assertIn("next to bare skin", p)
        self.assertTrue(p.endswith("sharp fine detail"))

    def test_hand_is_the_approved_hand_prompt(self):
        self.assertEqual(tile_prompt(Holds(hand=0.6), self.f), self.APPROVED_HAND)
        self.assertEqual(tile_prompt(Holds(hand=0.6, skin={"forearm": 0.2}, background=0.4), self.f), self.APPROVED_HAND)
        self.assertEqual(tile_prompt(Holds(skin={"hand": 0.6, "forearm": 0.2}), self.f), self.APPROVED_HAND)   # "hand" inside skin is the hand
        # the forearm is the larger skin here: a forearm tile, with the bar's words
        self.assertEqual(tile_prompt(Holds(hand=0.15, skin={"forearm": 0.6}), self.f),
                         f"restore a high quality photo of a young woman's forearm, {self.BAR_WORDS}")
        f = swim_form()
        f.skin.person = "woman"
        self.assertEqual(tile_prompt(Holds(hand=0.6), f), "restore a high quality photo of a woman's hand, natural skin texture")

    def dry(self):
        f = swim_form()
        f.hair.wetness = "dry"
        return f

    def test_wet_hair_is_clumped_locks_and_never_strands(self):
        p = tile_prompt(Holds(hair=0.8), self.f)
        self.assertEqual(p, f"{PF.OPENER} long black wet hair in clumped locks, sharp detail in every wet lock")
        self.assertNotIn("strand", p)
        p = tile_prompt(Holds(hair=0.6, background=0.4), self.f)
        self.assertIn("long black wet hair in clumped locks in front of a pale blue sea", p)
        self.assertNotIn("strand", p)
        self.assertNotIn("dry", p)

    def test_dry_hair_is_strands(self):
        f = self.dry()
        self.assertEqual(tile_prompt(Holds(hair=0.8), f), f"{PF.OPENER} long black hair, fine sharp individual strands")
        self.assertIn("long black hair strands hanging in front of a pale blue sea", tile_prompt(Holds(hair=0.6, background=0.4), f))

    def test_the_crown_has_no_length_no_waves_and_says_how_it_lies(self):
        f = swim_form()
        f.hair.lies = "wavy"
        f.hair.crown = "swept back from the hairline"
        p = tile_prompt(Holds(hair=0.9, hair_zone="crown"), f)
        self.assertEqual(p, f"{PF.OPENER} black wet hair swept back from the hairline in clumped locks, sharp detail in every wet lock")
        for word in ("wavy", "waves", "long", "strand"):
            self.assertNotIn(word, p)
        # the lengths of the same hair keep the waves
        self.assertIn("long black wavy wet hair in clumped locks", tile_prompt(Holds(hair=0.9, hair_zone="lengths"), f))
        # a crown with nothing known about how it lies still says where it is
        f.hair.crown = PF.CANT
        self.assertIn("black wet hair at the crown in clumped locks", tile_prompt(Holds(hair=0.9, hair_zone="crown"), f))
        # dry crown
        f = self.dry()
        f.hair.crown = "parted in the middle"
        self.assertEqual(tile_prompt(Holds(hair=0.9, hair_zone="crown"), f),
                         f"{PF.OPENER} black hair parted in the middle, fine sharp individual strands")

    def test_how_the_roots_lie_is_not_said_when_hair_lies_over_another_subject(self):
        f = self.dry()
        f.hair.crown = "with a fringe across the forehead"
        p = tile_prompt(Holds(hair=0.3, items={"bikini top": 0.6}, hair_zone="crown"), f)
        self.assertIn("strands of black hair at the crown falling over it", p)
        self.assertNotIn("fringe", p)

    def test_loose_ends_of_wet_hair(self):
        p = tile_prompt(Holds(hair=0.9, background=0.6, hair_zone="ends"), self.f)
        self.assertIn("in clumped locks with loose tapered ends in front of a pale blue sea", p)

    def test_hair_zone_changes_only_the_hair_words(self):
        a = tile_prompt(Holds(hair=0.9, hair_zone="lengths"), self.f)
        b = tile_prompt(Holds(hair=0.9), self.f)
        self.assertEqual(a, b)                                        # no zone means the lengths

    def test_behind_from_the_tile_overrides_the_form(self):
        p = tile_prompt(Holds(hair=0.6, background=0.4, behind="white clouds"), self.f)
        self.assertIn("in front of white clouds", p)
        self.assertNotIn("sea", p)

    def test_hair_dry_and_unknown_wetness_say_nothing_about_it(self):
        f = swim_form()
        for w in ("dry", PF.CANT):
            f.hair.wetness = w
            self.assertNotIn("wet", tile_prompt(Holds(hair=0.8), f))
        f.hair.wetness = "damp"
        self.assertIn("damp", tile_prompt(Holds(hair=0.8), f))

    def test_one_item_carries_material_finish_edges_hardware(self):
        p = tile_prompt(Holds(items={"bikini top": 0.8}), self.f)
        self.assertIn("a black bikini top", p)
        self.assertIn("smooth black swimsuit fabric with a faint sheen", p)
        self.assertIn("gathered ruched elastic edges", p)
        self.assertIn("small round polished metal studs", p)
        self.assertTrue(p.endswith("sharp fine detail"))
        # the fixed order: name, fabric, edges, hardware
        self.assertLess(p.index("fabric"), p.index("edges"))
        self.assertLess(p.index("edges"), p.index("studs"))

    def test_bottoms_carry_the_ties_with_their_knot(self):
        p = tile_prompt(Holds(items={"bikini bottoms": 0.7}), self.f)
        self.assertIn("thin round string ties knotted at the hip", p)
        self.assertNotIn("knotted", tile_prompt(Holds(items={"bikini bottoms": 0.7}), swim_form(knotted=False)))

    def test_hair_over_an_item_comes_after_the_item(self):
        p = tile_prompt(Holds(hair=0.3, items={"bikini top": 0.6}), self.f)
        self.assertIn("long black wet hair in clumped locks falling over it", p)
        self.assertLess(p.index("studs"), p.index("falling over it"))
        self.assertTrue(p.startswith(f"{PF.OPENER} a black bikini top"))

    def test_hair_larger_than_the_item_comes_first_and_keeps_the_item_details(self):
        p = tile_prompt(Holds(hair=0.6, items={"bikini top": 0.3}), self.f)
        self.assertIn("long black wet hair in clumped locks falling over a black bikini top", p)
        self.assertIn("small round polished metal studs", p)
        self.assertTrue(p.endswith("sharp detail in every wet lock"))
        p = tile_prompt(Holds(hair=0.6, items={"bikini top": 0.3}), self.dry())
        self.assertIn("long black hair falling over a black bikini top", p)
        self.assertTrue(p.endswith("fine sharp individual strands"))

    def test_second_item_is_named_briefly(self):
        p = tile_prompt(Holds(items={"bikini top": 0.5, "shorts": 0.3}), self.f)
        self.assertIn("next to blue shorts", p)
        self.assertNotIn("coarse woven", p)       # only the main item carries its details
        self.assertNotIn("next to", tile_prompt(Holds(items={"bikini top": 0.6, "shorts": 0.1}), self.f))

    def test_velvet_and_fur_trim(self):
        f = xmas_form()
        p = tile_prompt(Holds(items={"santa hat": 0.7}), f)
        self.assertIn("plush red velvet with a faint sheen", p)
        self.assertIn("fur trim along the edges", p)
        p = tile_prompt(Holds(items={"top": 0.7}), f)
        self.assertIn("small round polished metal buttons", p)

    def test_background_only_and_empty(self):
        self.assertIn("a pale blue sea", tile_prompt(Holds(background=0.9), self.f))
        with self.assertRaises(ValueError):
            tile_prompt(Holds(), self.f)
        with self.assertRaises(ValueError):
            tile_prompt(Holds(skin={"knee": 0.5}), self.f)
        with self.assertRaises(KeyError):
            tile_prompt(Holds(items={"cape": 0.5}), self.f)

    def test_below_the_minimum_share_nothing_is_named(self):
        p = tile_prompt(Holds(skin={"forearm": 0.9}, hair=0.04, items={"bikini top": 0.04}), self.f)
        self.assertNotIn("hair", p)
        self.assertNotIn("bikini", p)


class Faithfulness(unittest.TestCase):
    def test_no_hardware_word_when_the_check_said_no(self):
        f = swim_form(studs=False)
        for holds in (Holds(items={"bikini top": 0.8}), Holds(items={"bikini bottoms": 0.8}),
                      Holds(hair=0.3, items={"bikini top": 0.6}), Holds(hair=0.6, items={"bikini top": 0.3}),
                      Holds(items={"bikini top": 0.5, "bikini bottoms": 0.4})):
            p = tile_prompt(holds, f)
            self.assertIsNone(HARDWARE_WORDS.search(p), p)
        # and the fields of an unconfirmed hardware record never reach the text
        self.assertEqual(PF.hardware_phrase(f.items[0].hardware[0]), "")

    def test_a_pattern_only_when_the_check_said_yes(self):
        f = swim_form()
        it = f.items[0]
        it.pattern, it.p_pattern = PF.NONE, 0.2
        self.assertNotIn("gingham", tile_prompt(Holds(items={"bikini top": 0.8}), f))
        it.pattern, it.p_pattern = "gingham", 0.9
        self.assertIn("a gingham", tile_prompt(Holds(items={"bikini top": 0.8}), f))

    def test_unknown_fields_leave_the_detail_out(self):
        f = swim_form()
        it = f.items[0]
        it.material = it.surface = it.finish = it.edges = PF.CANT
        it.hardware, it.ties = [], Tie()
        p = tile_prompt(Holds(items={"bikini top": 0.8}), f)
        self.assertEqual(p, f"{PF.OPENER} a black bikini top, sharp fine detail")

    def test_every_describing_word_is_in_the_form_or_the_fixed_wording(self):
        """Change one form field and only that detail moves."""
        base = tile_prompt(Holds(items={"bikini top": 0.8}), swim_form())
        f = swim_form()
        f.items[0].finish = "glossy"
        changed = tile_prompt(Holds(items={"bikini top": 0.8}), f)
        self.assertEqual(changed, base.replace("with a faint sheen", "with a glossy shine"))
        f = swim_form()
        f.items[0].hardware[0].size = "large"
        self.assertEqual(tile_prompt(Holds(items={"bikini top": 0.8}), f), base.replace("small round", "large round"))
        f = swim_form()
        f.hair.wetness = "dry"
        self.assertNotIn("wet", tile_prompt(Holds(hair=0.8), f))

    def test_same_form_same_prompt(self):
        a, b = swim_form(), swim_form()
        for holds in (Holds(skin={"forearm": 0.7}, background=0.3), Holds(hair=0.6, background=0.4),
                      Holds(hair=0.3, items={"bikini top": 0.6}, background=0.1),
                      Holds(items={"bikini bottoms": 0.5, "shorts": 0.3}, skin={"hip": 0.2})):
            self.assertEqual(tile_prompt(holds, a), tile_prompt(holds, b))
            self.assertEqual(tile_prompt(holds, a), tile_prompt(holds, a))
        # the order the holds were written in changes nothing
        self.assertEqual(tile_prompt(Holds(skin={"forearm": 0.4, "midriff": 0.3}), a),
                         tile_prompt(Holds(skin={"midriff": 0.3, "forearm": 0.4}), a))

    def test_prompts_stay_under_the_text_encoder_limit(self):
        for f in (swim_form(), xmas_form()):
            tiles = [Holds(skin={p: 0.5}) for p in PF.PARTS] + [Holds(hand=0.7), Holds(hair=0.9, background=0.5)]
            tiles += [Holds(items={i.key: 0.5}, hair=0.3, background=0.3, skin={"neck": 0.2}) for i in f.items]
            for h in tiles:
                p = tile_prompt(h, f)
                n = PF.token_count(p)
                self.assertLess(n, PF.TOKEN_LIMIT, p)
                self.assertLess(n, 150, p)     # a prompt is a handful of phrases, never a paragraph


class Pick(unittest.TestCase):
    def test_a_long_option_list_can_still_choose(self):
        probs = {o: 0.02 for o in PF.MATERIALS}
        probs["velvet"], probs["satin"] = 0.30, 0.12
        self.assertEqual(PF.pick(probs), "velvet")        # 0.30 is under 0.45 but over twice the runner-up
        probs["satin"] = 0.20
        self.assertEqual(PF.pick(probs), PF.CANT)
        self.assertEqual(PF.pick({"wet": 0.5, "dry": 0.4, "damp": 0.1}), "wet")
        self.assertEqual(PF.pick({"wet": 0.40, "dry": 0.35, "damp": 0.25}), PF.CANT)
        self.assertEqual(PF.pick({"swept back": 0.426, "side": 0.234, "middle": 0.174, "fringe": 0.11, PF.CANT: 0.056}), "swept back")


class Rules(unittest.TestCase):
    def test_wet_and_damp_count_together_against_dry(self):
        self.assertEqual(PF.pick_wetness({"wet": 0.44, "damp": 0.36, "dry": 0.19}), "wet")
        self.assertEqual(PF.pick_wetness({"wet": 0.2, "damp": 0.45, "dry": 0.3}), "damp")
        self.assertEqual(PF.pick_wetness({"wet": 0.05, "damp": 0.1, "dry": 0.8}), "dry")
        self.assertEqual(PF.pick_wetness({"wet": 0.2, "damp": 0.2, "dry": 0.4}), PF.CANT)

    def test_a_cant_tell_heavy_answer_still_picks_the_real_option(self):
        probs = {"small": 0.286, "medium": 0.05, "large": 0.05, PF.CANT: 0.613}
        self.assertEqual(PF.pick(probs), "small")
        self.assertEqual(PF.pick({"small": 0.14, "medium": 0.1, "large": 0.1, PF.CANT: 0.66}), PF.CANT)

    def test_swimwear_is_swimsuit_fabric_by_name(self):
        it = Item(name="bikini bottoms", kind="bottoms", material="denim", surface="sparkly", finish="faint sheen")
        PF.swimwear_fix(it)
        self.assertEqual((it.material, it.surface, it.finish), ("swimsuit fabric", "smooth", "faint sheen"))
        sh = Item(name="shorts", kind="shorts", material="denim", surface="coarse woven")
        PF.swimwear_fix(sh)
        self.assertEqual(sh.material, "denim")


class ChoiceText(unittest.TestCase):
    def test_letters_and_hints(self):
        t = PF.choice_text("What is it made of?", ("velvet", "satin", PF.CANT))
        self.assertIn("A) velvet (a plush cloth", t)
        self.assertIn("B) satin (smooth", t)
        self.assertIn("C) can't tell\n", t)
        self.assertTrue(t.endswith("Answer with one letter."))
        for o in PF.HINTS:
            self.assertIn(o, PF.MATERIALS + PF.COLORS + PF.EDGES)


class HardwareKind(unittest.TestCase):
    def test_studs_and_buttons_are_one_fastener_until_the_check(self):
        probs = {"small metal studs, rivets or beads": 0.348, "buttons": 0.371, "a zip": 0.01,
                 "a buckle or clasp": 0.01, "none of these": 0.18}
        self.assertEqual(PF.pick(probs), PF.CANT)               # neither is picked alone
        self.assertEqual(PF.hardware_kind(probs), "buttons")    # but hardware is there; the check names the kind
        self.assertEqual(PF.hardware_kind({"none of these": 0.664, "a buckle or clasp": 0.274}), PF.NONE)


class ColorCheck(unittest.TestCase):
    def test_pixel_names(self):
        px = np.array([[10, 10, 10], [240, 240, 240], [120, 120, 120], [200, 30, 40], [60, 5, 10], [170, 200, 235],
                       [20, 30, 90], [230, 150, 170], [40, 140, 60]], np.uint8)
        self.assertEqual(PF.pixel_color_names(px), ["black", "white", "gray", "red", "red", "blue", "navy", "pink", "green"])

    def test_a_black_item_disagrees_with_pale_denim_and_not_with_its_own_sheen(self):
        px = np.array([[10, 10, 10], [25, 25, 30], [90, 90, 95], [170, 200, 235], [150, 150, 155]], np.uint8)
        self.assertEqual(list(PF.color_agreement(px, "black")), [True, True, True, False, False])

    def test_a_red_velvet_agrees_with_its_shaded_and_lit_folds_but_not_with_white_fur(self):
        folds = np.array([[200, 30, 40], [150, 20, 30], [60, 5, 10], [30, 3, 5], [230, 90, 100]], np.uint8)
        self.assertTrue(PF.color_agreement(folds, "red").all())
        self.assertFalse(PF.color_agreement(np.array([[245, 245, 245]], np.uint8), "red")[0])

    def test_no_color_or_an_unknown_one_disagrees_with_nothing(self):
        px = np.array([[10, 10, 10], [240, 240, 240]], np.uint8)
        self.assertTrue(PF.color_agreement(px, "").all())
        self.assertTrue(PF.color_agreement(px, "multicolor").all())


class Lister(unittest.TestCase):
    def test_free_text_names_become_the_fixed_ones(self):
        got = PF.normalize_listed(["Black bikini top with studs", "denim shorts or pants (partly visible, unbuttoned and folded down)",
                                   "stitched waistband with belt loops", "white tag", "string tie bikini bottoms", "santa hat",
                                   "gold hoop earrings", "bikini top"])
        self.assertEqual(got, ["bikini top", "shorts", "bikini bottoms", "santa hat", "earrings"])

    def test_parse_a_json_list_an_items_object_or_lines(self):
        self.assertEqual(PF.parse_listed('["bikini top", "denim shorts"]'), ["bikini top", "denim shorts"])
        self.assertEqual(PF.parse_listed('Sure: ["bikini top"] hope that helps'), ["bikini top"])
        self.assertEqual(PF.parse_listed('{"items": [{"name": "red top"}, {"name": "skirt"}], "hair": {}}'), ["red top", "skirt"])
        self.assertEqual(PF.parse_listed("- bikini top\n- 2. denim shorts\n"), ["bikini top", "denim shorts"])

    def test_a_listed_item_gets_its_crop_checks_and_what_only_the_parse_found_stays_flagged(self):
        views = FakeViews(items=("shorts", "bikini top", "microphone"))
        yes = {"item_shorts": 0.05, "acc_microphone": 0.95, "verify_microphone": 0.9}     # the yes/no missed the shorts
        asker = FakeAsker({"shorts|color": "blue", "shorts|material": "denim"}, yes)
        f = PF.tag_photo("fixture", asker, views, listed=["denim shorts or pants (partly visible)", "bikini top", "belt loops"])
        self.assertEqual([i.name for i in f.clothing], ["bikini top", "shorts"])
        self.assertEqual({i.name: i.source for i in f.items}, {"shorts": "listed", "bikini top": "listed", "microphone": "parse only"})
        m = f.meta["lister"]
        self.assertEqual((m["lister_only"], m["parse_only"], m["dropped"]), (["shorts", "bikini top"], ["microphone"], ["belt loops"]))
        self.assertEqual((f.item("shorts").color, f.item("shorts").material), ("blue", "denim"))
        self.assertNotIn("verify_shorts", asker.asked)
        self.assertIn("shorts|color", asker.asked)
        # without a lister nothing is flagged
        f = PF.tag_photo("fixture", FakeAsker({}, {"item_top": 0.9, "verify_top": 0.9}), FakeViews(items=("top",)))
        self.assertEqual({i.source for i in f.items}, {""})
        self.assertNotIn("lister", f.meta)

    def test_the_lister_is_asked_about_what_she_holds_and_wears_small(self):
        for word in ("holding", "earpieces", "hair pins", "nails"):
            self.assertIn(word, PF.LIST_QUESTION)


class SharedPixels(unittest.TestCase):
    def test_denim_inside_the_black_bottoms_mask_goes_to_the_shorts_only(self):
        """The photo 6 case: the shorts' mask lies half inside the bikini bottoms' mask. Dark pixels stay with the black item,
        pale blue ones go to the blue one, and no pixel is in both."""
        h, w = 4, 10
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:, :5] = (20, 20, 25)                         # black swimsuit
        rgb[:, 5:] = (170, 200, 235)                      # pale denim
        bottoms = np.zeros((h, w), bool)
        bottoms[:, :] = True                              # the SAM mask took everything
        shorts = np.zeros((h, w), bool)
        shorts[:, 3:] = True                              # and the shorts' mask runs two columns into the swimsuit
        out = PF.assign_shared({"bikini bottoms": bottoms, "shorts": shorts}, {"bikini bottoms": "black", "shorts": "blue"}, rgb)
        self.assertFalse((out["bikini bottoms"] & out["shorts"]).any())
        self.assertTrue(out["bikini bottoms"][:, :5].all())          # the black columns, shared or not, stay with the black item
        self.assertFalse(out["bikini bottoms"][:, 5:].any())         # the denim columns leave it
        self.assertTrue(out["shorts"][:, 5:].all())
        self.assertFalse(out["shorts"][:, :5].any())
        self.assertTrue(PF.assign_shared({"a": bottoms}, {"a": "black"}, rgb)["a"].all())      # one item: nothing changes

    def test_a_white_collar_over_a_red_top(self):
        rgb = np.zeros((2, 4, 3), np.uint8)
        rgb[:, :2] = (200, 30, 40)
        rgb[:, 2:] = (245, 245, 245)
        top = np.ones((2, 4), bool)
        collar = np.zeros((2, 4), bool)
        collar[:, 1:] = True
        out = PF.assign_shared({"top": top, "collar": collar}, {"top": "red", "collar": "white"}, rgb)
        self.assertEqual(out["top"].tolist(), [[True, True, False, False]] * 2)
        self.assertEqual(out["collar"].tolist(), [[False, False, True, True]] * 2)


class ListerWins(unittest.TestCase):
    def tag(self, listed, yes, views):
        return PF.tag_photo("fixture", FakeAsker({}, yes), views, listed=listed)

    def test_a_listed_general_name_beats_a_parse_only_specific_one(self):
        views = FakeViews(items=("top", "bikini top"))
        yes = {"item_bikini top": 0.9, "verify_bikini top": 0.9}
        f = self.tag(["top"], yes, views)
        self.assertEqual([i.name for i in f.clothing], ["top"])
        self.assertEqual(f.item("top").source, "listed")
        # without the lister the specific name wins as before
        f = PF.tag_photo("fixture", FakeAsker({}, {**yes, "item_top": 0.9, "verify_top": 0.9}), views)
        self.assertEqual([i.name for i in f.clothing], ["bikini top"])

    def test_a_listed_smaller_name_beats_a_larger_parse_only_one_on_the_same_thing(self):
        views = FakeViews(items=("top", "dress"))
        views.areas = {"top": 3000.0, "dress": 9000.0}
        views.overlaps = {frozenset(("top", "dress")): 0.95}
        yes = {"item_dress": 0.9, "verify_dress": 0.9}
        f = self.tag(["top"], yes, views)
        self.assertEqual([i.name for i in f.clothing], ["top"])
        f = self.tag(["dress"], {"item_top": 0.9, "verify_top": 0.9}, views)      # listed larger one: the smaller parse-only goes, as before
        self.assertEqual([i.name for i in f.clothing], ["dress"])


class KindOf(unittest.TestCase):
    def test_words(self):
        for name, kind in (("bikini top", "top"), ("bikini bottoms", "bottoms"), ("denim shorts", "shorts"),
                           ("santa hat", "hat"), ("wrist cuffs", "cuffs"), ("microphone", "microphone"),
                           ("string ties", "clothing"), ("earrings", "earring"), ("fur collar", "collar"),
                           ("red skirt", "skirt"), ("choker", "choker")):
            self.assertEqual(PF.kind_of(name), kind, name)
        self.assertTrue(PF.is_accessory("ring"))
        self.assertFalse(PF.is_accessory("string bikini"))


class Holds_(unittest.TestCase):
    def masks(self):
        H = W = 100
        z = lambda: np.zeros((H, W), bool)   # noqa: E731
        hair, sea, bg, arm, top, cloud, hw = z(), z(), z(), z(), z(), z(), z()
        hair[:, :30] = True
        arm[:50, 30:60] = True
        top[50:, 30:60] = True
        hw[60:62, 40:50] = True            # 20 px of studs on the top
        bg[:, 60:] = True
        sea[50:, 60:] = True
        cloud[:50, 60:] = True
        return {"hair": hair, "background": bg, "part:forearm": arm, "item:top": top, "hw:top": hw,
                "zone:a pale blue sea": sea, "zone:white clouds": cloud, "scale": np.float32(4.0)}

    def test_shares_are_of_the_pixels_the_tile_draws(self):
        h = PF.holds_from_masks(self.masks(), 0, 0, 400)           # the whole mask: 400 frame px at scale 4
        self.assertAlmostEqual(h.hair, 0.5)                         # the person is 60% of the tile; hair is 30 of it
        self.assertAlmostEqual(h.skin["forearm"], 0.25)
        self.assertAlmostEqual(h.items["top"], 0.25)
        self.assertAlmostEqual(h.background, 0.4)                   # the background is judged on the whole tile
        self.assertEqual(h.hand, 0.0)

    def test_a_draw_mask_sets_what_the_shares_are_of(self):
        m = self.masks()
        draw = np.zeros((100, 100), bool)
        draw[:, :30] = True                                         # the tile is there for the hair only
        h = PF.holds_from_masks(m, 0, 0, 400, draw=draw)
        self.assertAlmostEqual(h.hair, 1.0)
        self.assertEqual(h.items, {})

    def test_a_sliver_of_hair_over_the_sea_is_still_a_hair_tile(self):
        """2781 px of hair in a 1024 x 1024 tile of sea: the prompt is the hair in front of the sea, not the sea."""
        H = W = 400
        hair, bg, sea = (np.zeros((H, W), bool) for _ in range(3))
        hair[100:100 + 14, 100:100 + 49] = True                     # 686 mask px = 10976 frame px at scale 4 (a sliver)
        bg[:] = True
        bg &= ~hair
        sea[:] = True
        sea &= ~hair
        masks = {"hair": hair, "background": bg, "zone:a pale blue sea": sea, "scale": np.float32(4.0)}
        h = PF.holds_from_masks(masks, 0, 0, 1024)
        self.assertLess(hair.sum() * 16 / 1024 ** 2, 0.05)          # far under the old 5% minimum of the tile
        self.assertAlmostEqual(h.hair, 1.0)
        self.assertGreater(h.background, 0.9)
        p = tile_prompt(h, swim_form())
        self.assertIn("long black wet hair in clumped locks in front of a pale blue sea", p)
        self.assertTrue(p.endswith("sharp detail in every wet lock"))

    def test_behind_is_the_zone_with_most_background_pixels_in_the_tile(self):
        m = self.masks()
        self.assertEqual(PF.holds_from_masks(m, 240, 200, 160).behind, "a pale blue sea")
        self.assertEqual(PF.holds_from_masks(m, 240, 0, 160).behind, "white clouds")

    def test_a_tile_over_the_edge_is_judged_on_the_part_inside(self):
        m = self.masks()
        h = PF.holds_from_masks(m, 300, 0, 400)
        self.assertAlmostEqual(h.background, 1.0)
        self.assertEqual(h.hair, 0.0)
        with self.assertRaises(ValueError):
            PF.holds_from_masks(m, 500, 0, 100)
        # the scale argument beats the stored one
        self.assertAlmostEqual(PF.holds_from_masks(m, 0, 0, 100, scale=1.0).hair, 0.5)

    def test_hardware_only_in_tiles_that_hold_a_piece_of_it(self):
        m = self.masks()
        f = swim_form()
        f.items[0].name = "top"
        f.items[0].kind = "top"
        h = PF.holds_from_masks(m, 120, 252, 80)                    # part of the top's area, no studs in it
        self.assertEqual(h.hardware, {})
        self.assertIsNone(HARDWARE_WORDS.search(tile_prompt(h, f)))
        h = PF.holds_from_masks(m, 120, 200, 400)                   # the studs are in this one
        self.assertIn("top", h.hardware)
        self.assertIn("studs", tile_prompt(h, f))
        # no hardware layer in the masks: unknown, so the form's hardware is named as before
        m2 = {k: v for k, v in m.items() if not k.startswith("hw:")}
        h = PF.holds_from_masks(m2, 120, 252, 80)
        self.assertIsNone(h.hardware)
        self.assertIn("studs", tile_prompt(h, f))


class FakeAsker(PF.Asker):
    """Answers by question id (the part before the first '|' or the full id) from a table; unknown choices take the
    option named in `pick`, unknown checks the probability in `p`."""

    def __init__(self, choices: dict, yes: dict, default_yes: float = 0.05):
        self.choices, self.yes, self.default_yes = choices, yes, default_yes
        self.asked = []

    def ask(self, reqs):
        out = []
        for q in reqs:
            self.asked.append(q.qid)
            if q.kind == "choice":
                want = self.choices.get(q.qid, PF.CANT if PF.CANT in q.options else q.options[-1])
                out.append({o: (0.9 if o == want else 0.1 / max(1, len(q.options) - 1)) for o in q.options})
            else:
                out.append(self.yes.get(q.qid, self.default_yes))
        return out


class FakeViews(PF.Views):
    def __init__(self, items=(), zones=()):
        self.photo, self.hair = object(), object()
        self.items_with_masks, self.zones_with_masks = set(items), set(zones)
        self.areas, self.overlaps = {}, {}
        self.splits, self.piece_list, self.accepted, self.hw = {}, [], [], {}

    def item(self, name):
        return object() if name in self.items_with_masks else None

    def zone(self, noun):
        return object() if noun in self.zones_with_masks else None

    def color_split(self, name, color):
        return self.splits.get(name, [])

    def pieces(self, known):
        return self.piece_list

    def hardware_pixels(self, name, kind, names):
        return self.hw.get((name, kind), (5, 300, (150.0, 150.0, 155.0)))

    def accept(self, pid, name):
        self.accepted.append((pid, name))
        self.items_with_masks.add(name)

    def area(self, name):
        return self.areas.get(name, 1000.0)

    def overlap(self, a, b):
        return self.overlaps.get(frozenset((a, b)), 0.0)

    def zone_share(self, noun):
        return {"sea": 0.5, "water": 0.45, "sky": 0.2, "clouds": 0.1}.get(noun, 0.0)


class TagFlow(unittest.TestCase):
    def tag(self, hw_check: float, edge_check: float = 0.9, **extra):
        choices = {"person": "young woman", "hair_color": "black", "hair_length": "long", "hair_wet": "wet",
                   "hair_lies": "straight", "lighting": "bright sunlight", "place": "outdoors", "skin_tone": "light",
                   "skin_smooth": "smooth", "bikini top|color": "black", "bikini top|material": "swimsuit fabric",
                   "bikini top|surface": "smooth", "bikini top|finish": "faint sheen",
                   "bikini top|hw_which": "small metal studs, rivets or beads",
                   "bikini top|ties": PF.NONE, "bikini top|hw_size": "small", "bikini top|hw_shape": "round",
                   "bikini top|hw_shine": "polished", "bikini top|hw_color": "silver", "bikini top|hw_material": "metal",
                   "zone|sea|color": "pale blue", **extra}
        yes = {"item_bikini top": 0.9, "item_top": 0.8, "item_hat": 0.1, "acc_microphone": 0.7, "zone_sea": 0.9,
               "bare_forearm": 0.9, "bare_hand": 0.8, "bare_thigh": 0.1, "bikini top|hw_check": hw_check,
               "bikini top|pattern": 0.1, "bikini top|edge_gathered ruched elastic": edge_check, "verify_bikini top": 0.9, "verify_top": 0.9, "zone_water": 0.9}
        asker = FakeAsker(choices, yes)
        views = FakeViews(items=("bikini top", "top"), zones=("sea",))
        return PF.tag_photo("fixture", asker, views), asker

    def test_form_from_answers(self):
        f, _ = self.tag(0.9)
        self.assertEqual(f.hair.wetness, "wet")
        self.assertEqual(f.skin.bare["forearm"], "yes")
        self.assertEqual(f.skin.bare["thigh"], "no")
        self.assertEqual([i.name for i in f.clothing], ["bikini top"])        # "top" is replaced by the specific name
        self.assertEqual(f.scene.behind, ["a pale blue sea"])
        it = f.item("bikini top")
        self.assertEqual((it.color, it.material, it.finish), ("black", "swimsuit fabric", "faint sheen"))
        self.assertTrue(it.hardware[0].visible)
        p = tile_prompt(Holds(items={"bikini top": 0.8}), f)
        self.assertIn("small round polished metal studs", p)

    def test_velvet_is_plush_whatever_the_surface_answer_was(self):
        f, _ = self.tag(0.9, **{"bikini top|material": "velvet", "bikini top|surface": "fluffy"})
        # a bikini name forces swimsuit fabric, so use the plain top through a second name
        self.assertEqual(f.item("bikini top").material, "swimsuit fabric")
        it = Item(name="top", kind="top", material="velvet", surface="fluffy")
        it.surface = PF.MATERIAL_SURFACE.get(it.material, it.surface)
        self.assertEqual(it.surface, "plush")

    def test_two_names_on_one_garment_keep_the_larger(self):
        yes = {"item_dress": 0.9, "item_top": 0.8, "verify_dress": 0.9, "verify_top": 0.9}
        views = FakeViews(items=("dress", "top"))
        views.areas = {"dress": 9000.0, "top": 3000.0}
        views.overlaps = {frozenset(("dress", "top")): 0.95}
        f = PF.tag_photo("fixture", FakeAsker({}, yes), views)
        self.assertEqual([i.name for i in f.clothing], ["dress"])
        views.overlaps = {frozenset(("dress", "top")): 0.2}       # two separate garments stay two
        f = PF.tag_photo("fixture", FakeAsker({}, yes), views)
        self.assertEqual([i.name for i in f.clothing], ["top", "dress"])

    def test_the_part_of_a_mask_that_disagrees_with_its_color_becomes_its_own_item(self):
        """The shorts that sat inside the bikini bottoms' mask: cut off, named from their own crop, tagged by themselves."""
        yes = {"item_bikini bottoms": 0.9, "verify_bikini bottoms": 0.9, "piece|bikini bottoms#1|shorts": 0.52,
               "piece|bikini bottoms#1|bikini bottoms": 0.43}
        choices = {"bikini bottoms|color": "black", "shorts|color": "blue", "shorts|material": "denim"}
        views = FakeViews(items=("bikini bottoms",))
        views.splits = {"bikini bottoms": [("bikini bottoms#1", object())]}
        asker = FakeAsker(choices, yes)
        f = PF.tag_photo("fixture", asker, views)
        self.assertEqual(sorted(i.name for i in f.clothing), ["bikini bottoms", "shorts"])
        self.assertEqual(views.accepted, [("bikini bottoms#1", "shorts")])
        self.assertEqual((f.item("shorts").color, f.item("shorts").material), ("blue", "denim"))
        self.assertEqual(asker.asked.count("bikini bottoms|color"), 2)      # the cut item is asked again on its new crop

    def test_a_part_that_is_the_items_own_trim_cuts_nothing(self):
        yes = {"item_bikini bottoms": 0.9, "verify_bikini bottoms": 0.9, "piece|bikini bottoms#1|bikini bottoms": 0.8,
               "piece|bikini bottoms#1|shorts": 0.3}
        views = FakeViews(items=("bikini bottoms",))
        views.splits = {"bikini bottoms": [("bikini bottoms#1", object())]}
        f = PF.tag_photo("fixture", FakeAsker({"bikini bottoms|color": "black"}, yes), views)
        self.assertEqual([i.name for i in f.clothing], ["bikini bottoms"])
        self.assertEqual(views.accepted, [])
        # the same for a Santa hat whose white band comes out as a hat
        yes = {"item_santa hat": 0.9, "verify_santa hat": 0.9, "piece|santa hat#1|hat": 0.7, "piece|santa hat#1|collar": 0.4}
        views = FakeViews(items=("santa hat",))
        views.splits = {"santa hat": [("santa hat#1", object())]}
        f = PF.tag_photo("fixture", FakeAsker({"santa hat|color": "red"}, yes), views)
        self.assertEqual([i.name for i in f.clothing], ["santa hat"])
        # nothing sure (two close names) cuts nothing either
        yes = {"item_bikini bottoms": 0.9, "verify_bikini bottoms": 0.9, "piece|bikini bottoms#1|shorts": 0.52,
               "piece|bikini bottoms#1|skirt": 0.50}
        views = FakeViews(items=("bikini bottoms",))
        views.splits = {"bikini bottoms": [("bikini bottoms#1", object())]}
        f = PF.tag_photo("fixture", FakeAsker({"bikini bottoms|color": "black"}, yes), views)
        self.assertEqual([i.name for i in f.clothing], ["bikini bottoms"])

    def test_a_dress_cut_from_a_top_is_the_tops_own_trim_not_a_second_garment(self):
        yes = {"item_top": 0.9, "verify_top": 0.9, "piece|top#1|dress": 0.7, "piece|top#1|skirt": 0.2}
        views = FakeViews(items=("top",))
        views.splits = {"top": [("top#1", object())]}
        f = PF.tag_photo("fixture", FakeAsker({"top|color": "red"}, yes), views)
        self.assertEqual([i.name for i in f.clothing], ["top"])
        yes = {"item_top": 0.9, "verify_top": 0.9, "piece|top#1|skirt": 0.7, "piece|top#1|dress": 0.2}      # a skirt is another garment
        f = PF.tag_photo("fixture", FakeAsker({"top|color": "red"}, yes), views)
        self.assertEqual(sorted(i.name for i in f.clothing), ["skirt", "top"])

    def test_materials_fit_the_accessory(self):
        asker = FakeAsker({}, {})
        reqs = PF.stage_two_item("microphone", object(), "microphone")
        self.assertNotIn("faux fur", next(q for q in reqs if q.qid.endswith("|material")).options)
        reqs = PF.stage_two_item("earrings", object(), "earring")
        self.assertIn("faux fur", next(q for q in reqs if q.qid.endswith("|material")).options)

    def test_clothing_no_item_covers_is_named_from_its_own_crop(self):
        yes = {"item_top": 0.9, "verify_top": 0.9, "piece|piece#1|skirt": 0.8}
        views = FakeViews(items=("top",))
        views.piece_list = [("piece#1", object())]
        f = PF.tag_photo("fixture", FakeAsker({}, yes), views)
        self.assertEqual(sorted(i.name for i in f.clothing), ["skirt", "top"])
        views = FakeViews(items=("top",))
        views.piece_list = [("piece#1", object())]
        f = PF.tag_photo("fixture", FakeAsker({}, {"item_top": 0.9, "verify_top": 0.9}), views)    # nothing says yes
        self.assertEqual([i.name for i in f.clothing], ["top"])

    def tag_with(self, views, **extra):
        choices = {"bikini top|color": "black", "bikini top|hw_which": "small metal studs, rivets or beads",
                   "bikini top|hw_size": "small", "bikini top|hw_shape": "round", "bikini top|hw_shine": "polished",
                   "bikini top|hw_color": "gold", **extra}
        yes = {"item_bikini top": 0.9, "verify_bikini top": 0.9, "bikini top|hw_check": 0.95}
        return PF.tag_photo("fixture", FakeAsker(choices, yes), views)

    def test_a_studs_color_is_named_only_when_the_pixels_agree(self):
        views = FakeViews(items=("bikini top",))
        views.hw = {("bikini top", "studs"): (22, 4000, (138.0, 131.0, 123.0))}      # near neutral: silver or chrome
        f = self.tag_with(views)
        h = f.item("bikini top").hardware[0]
        self.assertEqual((h.measured, h.color), ("silver", PF.CANT))                  # the tagger said gold: no color at all
        self.assertIn("small round polished metal studs", tile_prompt(Holds(items={"bikini top": 0.8}), f))
        self.assertNotIn("gold", tile_prompt(Holds(items={"bikini top": 0.8}), f))
        views.hw = {("bikini top", "studs"): (22, 4000, (200.0, 160.0, 60.0))}       # warm yellow: the tagger is right
        f = self.tag_with(views)
        self.assertEqual(f.item("bikini top").hardware[0].color, "gold")
        self.assertIn("small round polished gold metal studs", tile_prompt(Holds(items={"bikini top": 0.8}), f))

    def test_two_studs_are_not_a_row_of_studs_and_no_pieces_drops_the_hardware(self):
        views = FakeViews(items=("bikini top",))
        views.hw = {("bikini top", "studs"): (2, 360, (208.0, 200.0, 195.0))}        # the shorts' two rivets
        f = self.tag_with(views)
        self.assertEqual(f.item("bikini top").hardware, [])
        self.assertIsNone(HARDWARE_WORDS.search(tile_prompt(Holds(items={"bikini top": 0.8}), f)))
        views.hw = {("bikini top", "studs"): (0, 0, None)}
        self.assertEqual(self.tag_with(views).item("bikini top").hardware, [])

    def test_metal_color_from_pixels(self):
        self.assertEqual(PF.metal_color((138, 131, 123)), "silver")
        self.assertEqual(PF.metal_color((220, 220, 225)), "silver")
        self.assertEqual(PF.metal_color((200, 160, 60)), "gold")
        self.assertEqual(PF.metal_color((20, 18, 18)), "black")
        self.assertEqual(PF.metal_color((200, 60, 60)), "")

    def test_hardware_keeps_what_the_tagger_saw(self):
        f, _ = self.tag(0.9)
        h = f.item("bikini top").hardware[0]
        self.assertGreater(h.p_kind, 0.5)
        self.assertEqual(set(h.probs), {"size", "shape", "shine", "color", "material"})
        self.assertAlmostEqual(sum(h.probs["color"].values()), 1.0, places=1)

    def test_edge_style_stays_only_when_its_own_check_agrees(self):
        f, _ = self.tag(0.9, edge_check=0.9)
        self.assertEqual(f.item("bikini top").edges, "gathered ruched elastic")
        f, _ = self.tag(0.9, edge_check=0.4)
        self.assertEqual(f.item("bikini top").edges, PF.CANT)
        self.assertNotIn("edges", tile_prompt(Holds(items={"bikini top": 0.8}), f))

    def test_the_edge_style_with_the_best_check_wins(self):
        f, _ = self.tag(0.9, edge_check=0.8, **{})
        self.assertEqual(f.item("bikini top").edges, "gathered ruched elastic")
        f, asker = self.tag(0.9, edge_check=0.9)
        self.assertIn("bikini top|edge_fur trim", asker.asked)       # every style is asked on its own

    def test_microphone_has_no_mask_and_stays_out_below_the_bar(self):
        f, _ = self.tag(0.9)
        self.assertEqual(f.accessories, [])      # p 0.7 and no mask: needs 0.9 to count without one

    def test_hardware_the_check_refuses_never_reaches_the_form_or_the_prompt(self):
        f, asker = self.tag(0.5)
        self.assertEqual(f.item("bikini top").hardware, [])
        self.assertIsNone(HARDWARE_WORDS.search(tile_prompt(Holds(items={"bikini top": 0.8}), f)))
        self.assertTrue(any(r["id"] == "bikini top|hw_check" and r["answer"] == "no" for r in f.raw))

    def test_no_hardware_question_when_the_choice_says_none(self):
        f, asker = self.tag(0.9, **{"bikini top|hw_which": "none of these"})
        self.assertNotIn("bikini top|hw_check", asker.asked)
        self.assertEqual(f.item("bikini top").hardware, [])

    def test_ties_questions_only_when_ties_exist(self):
        f, asker = self.tag(0.9, **{"bikini top|ties": "thin round string ties", "bikini top|ties_where": "at the neck"})
        self.assertIn("bikini top|ties_knot", asker.asked)
        self.assertEqual(f.item("bikini top").ties.where, "at the neck")
        self.assertFalse(f.item("bikini top").ties.knotted)      # p_yes 0.05
        f2, asker2 = self.tag(0.9)
        self.assertNotIn("bikini top|ties_knot", asker2.asked)

    def test_every_question_is_in_raw_with_its_answer(self):
        f, asker = self.tag(0.9)
        self.assertEqual(sorted(r["id"] for r in f.raw), sorted(asker.asked))
        for r in f.raw:
            self.assertIn("answer", r)
            self.assertIn("question", r)

    def test_questions_are_narrow_and_fixed(self):
        """The same fixed list for every photo: asking twice gives the same question ids in the same order."""
        _, a1 = self.tag(0.9)
        _, a2 = self.tag(0.9)
        self.assertEqual(a1.asked, a2.asked)
        first = PF.stage_one(object(), object())
        self.assertTrue(all(q.kind in ("choice", "yesno") for q in first))
        for q in first:
            if q.kind == "choice":
                self.assertLessEqual(len(q.options), 26)
                self.assertTrue({PF.CANT, "other", PF.NONE} & set(q.options), q.qid)


class Files(unittest.TestCase):
    def test_roundtrip(self):
        f = swim_form()
        f.raw = [{"id": "x", "answer": "y"}]
        with tempfile.TemporaryDirectory() as d:
            p = f.save(Path(d) / "form.json")
            g = PhotoForm.load(p)
        self.assertEqual(g.to_dict(), f.to_dict())
        self.assertEqual(tile_prompt(Holds(items={"bikini bottoms": 0.7}), f), tile_prompt(Holds(items={"bikini bottoms": 0.7}), g))

    def test_skin_caption_carries_part_tone_and_light(self):
        f = swim_form()
        cap = PF.skin_caption(f, "shoulder", "Epsilon")
        self.assertIn("a young woman's bare shoulder, smooth youthful skin", cap)
        self.assertTrue(cap.startswith("Epsilon, "))
        self.assertIn("light skin tone", cap)
        self.assertIn("lit by bright sunlight", cap)
        with self.assertRaises(ValueError):
            PF.skin_caption(f, "knee")


class CachedForms(unittest.TestCase):
    """The six cached forms (data\\prompt_form), when they're there: no prompt names hardware the form's check refused."""

    def test_cached_forms_prompts(self):
        files = sorted((ROOT / "data" / "prompt_form").glob("*/form.json"))
        if not files:
            self.skipTest("no cached forms")
        for p in files:
            f = PhotoForm.load(p)
            for it in f.items:
                shown = {h.kind.rstrip("s") for h in it.hardware if h.visible}
                for share in (0.2, 0.8):
                    pr = tile_prompt(Holds(items={it.key: share}, hair=0.1), f)
                    found = {m.group(1).rstrip("s") for m in HARDWARE_WORDS.finditer(pr)}
                    self.assertLessEqual(found, shown, f"{p.parent.name}: {pr}")
                    self.assertLess(PF.token_count(pr), PF.TOKEN_LIMIT)


if __name__ == "__main__":
    unittest.main()
