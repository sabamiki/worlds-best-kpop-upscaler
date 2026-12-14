"""Member matching against every confirmed face instead of one average face per member (issue #11).

A face is scored against each member by the mean cosine of her K most similar
gallery faces, once with AdaFace and once with ArcFace. It is auto-accepted only
when both models pick the same member and each clears its own floor and margin.
Everything else goes to review with a reason, except a face that matches a known
not-GROUP face (from Charles's "not GROUP" folder) better than any member, which
is labeled not-GROUP so the same person never comes back to review.

Context (the post label, a member named in a caption or file name, and the
Discord message a photo came in) only breaks near-ties. It never overrides a face
both models are clear on, and a clear face that disagrees with its post label
sends the photo to review.

The gallery remembers where each face came from: "seed" (the member posts),
"charles" (his hand sorts, always trusted) and "auto" (auto-accepted faces that
cleared the stricter learning bar). Calibration and the learning bar use the
trusted faces only, so one wrong auto guess can't teach the matcher to repeat it.

Pure numpy: the tests run without torch.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from . import refs, sort_seeds

K = 5                      # issue #11: score a member by her top 5 most similar gallery faces
CROSS_BUFFER = 0.03        # #9 rule (commit 828d0d1): floor = the highest score another member ever reaches, plus this
MARGIN_FIXED = 0.25        # #9 rule: the best member must beat the second by this much
OWN_PCT = 5.0              # reported only: the trusted faces' own 5th percentile, the "old" values #9 compared against
LEARN_ABOVE_FLOOR = 0.10   # learning bar: an auto face joins the gallery only this far above the floor in both models
LEARN_MARGIN = 0.35        # and this far ahead of the second member in both (the seeds' own 5th percentile margin is about 0.33)
FLOOR_DEFAULT = 0.45       # only when the gallery has fewer than two members to compare; the #9 seed floor was 0.453
SHOOT_FLAG_MIN = 2         # a shoot needs this many other confident photos of one member before a disagreement is flagged
NOT_GROUP = "not GROUP"
SEED, CHARLES, AUTO = "seed", "charles", "auto"
TRUSTED = (SEED, CHARLES)
_RANK = {AUTO: 0, SEED: 1, CHARLES: 2}  # a later entry for the same face replaces an earlier one of equal or lower rank
MODELS = (("ada", "ada_rgb"), ("arc", "arc"))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Gallery:
    """Labeled face embeddings with their source. Keys are "<post>/<file name>#<face index>"."""

    def __init__(self):
        self.keys: list[str] = []
        self.labels: list[str] = []
        self.sources: list[str] = []
        self._vecs: dict[str, list[np.ndarray]] = {m: [] for m, _ in MODELS}
        self._pos: dict[str, int] = {}
        self._mats: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.keys)

    def add(self, key: str, label: str, source: str, ada, arc) -> bool:
        """Adds one face. Charles's call replaces anything for the same face; an auto guess never replaces a seed or his call."""
        old = self._pos.get(key)
        if old is not None:
            if _RANK[source] < _RANK[self.sources[old]]:
                return False
            self.labels[old], self.sources[old] = label, source
            self._vecs["ada"][old], self._vecs["arc"][old] = unit(ada), unit(arc)
        else:
            self._pos[key] = len(self.keys)
            self.keys.append(key)
            self.labels.append(label)
            self.sources.append(source)
            self._vecs["ada"].append(unit(ada))
            self._vecs["arc"].append(unit(arc))
        self._mats.clear()
        return True

    def subset(self, sources=None, labels=None, drop_keys=()) -> "Gallery":
        out = Gallery()
        drop = set(drop_keys)
        for i, key in enumerate(self.keys):
            if key in drop:
                continue
            if sources is not None and self.sources[i] not in sources:
                continue
            if labels is not None and self.labels[i] not in labels:
                continue
            out.add(key, self.labels[i], self.sources[i], self._vecs["ada"][i], self._vecs["arc"][i])
        return out

    def without_source(self, source: str) -> "Gallery":
        return self.subset(sources=[s for s in _RANK if s != source])

    def matrix(self, model: str) -> np.ndarray:
        if model not in self._mats:
            rows = self._vecs[model]
            self._mats[model] = np.stack(rows) if rows else np.zeros((0, 512))
        return self._mats[model]

    def label_array(self) -> np.ndarray:
        return np.asarray(self.labels, dtype=object)

    def counts(self) -> dict[str, Counter]:
        out: dict[str, Counter] = {}
        for lab, src in zip(self.labels, self.sources):
            out.setdefault(lab, Counter())[src] += 1
        return out

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, keys=np.asarray(self.keys, dtype=str), labels=np.asarray(self.labels, dtype=str),
                 sources=np.asarray(self.sources, dtype=str),
                 ada=self.matrix("ada").astype(np.float32), arc=self.matrix("arc").astype(np.float32))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Gallery":
        g = cls()
        path = Path(path)
        if not path.is_file():
            return g
        with np.load(path, allow_pickle=False) as z:
            for key, lab, src, a, b in zip(z["keys"], z["labels"], z["sources"], z["ada"], z["arc"]):
                g.add(str(key), str(lab), str(src), a, b)
        return g


# -- scoring ------------------------------------------------------------------------------

def knn_scores(gallery: Gallery, model: str, vec, k: int = K, exclude=()) -> dict[str, float]:
    """Label -> mean cosine of the k most similar gallery faces with that label. exclude: keys to leave out (the face itself)."""
    if not len(gallery):
        return {}
    sims = gallery.matrix(model) @ unit(vec)
    labels = gallery.label_array()
    keep = np.ones(len(sims), dtype=bool)
    if exclude:
        keep &= ~np.isin(np.asarray(gallery.keys, dtype=object), list(exclude))
    out = {}
    for lab in sorted(set(labels[keep])):
        top = np.sort(sims[keep & (labels == lab)])[::-1][:k]
        out[str(lab)] = float(top.mean())
    return out


def model_view(scores: dict[str, float], cal: dict, members=refs.MEMBERS) -> dict:
    """One model's verdict: best member, its score, the margin over the second, and whether it clears floor and margin."""
    ranked = sorted(((m, s) for m, s in scores.items() if m in members), key=lambda kv: -kv[1])
    best, best_s = ranked[0] if ranked else (None, -1.0)
    second, second_s = ranked[1] if len(ranked) > 1 else (None, -1.0)
    margin = best_s - second_s
    return {"member": best, "score": best_s, "second": second, "second_score": second_s, "margin": margin,
            "above_floor": best_s >= cal["floor"], "clears": best_s >= cal["floor"] and margin >= cal["margin"],
            "neg": scores.get(NOT_GROUP), "scores": scores}


def _near_tie(view: dict, member: str, cal: dict) -> bool:
    """The face could be this member: she clears the floor and nobody beats her by the full margin."""
    s = view["scores"].get(member)
    return s is not None and s >= cal["floor"] and view["score"] - s < cal["margin"]


def _strong(view: dict, cal: dict) -> bool:
    """The learning bar: well above the floor and well ahead of the second member."""
    return view["score"] >= cal["learn_floor"] and view["margin"] >= cal["learn_margin"]


def decide_face(face: dict, gallery: Gallery, cal: dict, k: int = K, exclude=(), priors=(),
                members=refs.MEMBERS) -> dict:
    """One face against the gallery.

    cal: {"ada": {"floor", "margin"}, "arc": {...}}. priors: (member, source) pairs, strongest first.
    Returns status accept, review, not-group, unknown (matches none of the five) or tiny, with member,
    reason, prior (the source that broke a tie, or None), strong (cleared the learning bar) and the
    per-model views.
    """
    base = {"member": None, "reason": "", "prior": None, "strong": False, "views": {}, "guess": (None, None)}
    if face.get("width_px", 0) < sort_seeds.TINY_PX:
        return {**base, "status": "tiny", "reason": "too small"}
    views = {m: model_view(knn_scores(gallery, m, face[key], k, exclude), cal[m], members) for m, key in MODELS}
    a, b = views["ada"], views["arc"]
    base.update(views=views, guess=(a["member"], round(a["score"], 4) if a["member"] else None))
    neg_wins = [v["neg"] is not None and v["neg"] >= cal[m]["floor"] and v["neg"] > v["score"] for m, v in views.items()]
    if all(neg_wins):
        return {**base, "status": "not-group", "reason": "matches a known not-GROUP face"}
    if a["clears"] and b["clears"]:
        if a["member"] != b["member"]:
            return {**base, "status": "review", "reason": f"models disagree (AdaFace {a['member']}, ArcFace {b['member']})"}
        if any(neg_wins):
            return {**base, "status": "review", "member": a["member"], "reason": "one model matches a known not-GROUP face"}
        strong = _strong(a, cal["ada"]) and _strong(b, cal["arc"])
        return {**base, "status": "accept", "member": a["member"], "strong": strong}
    if not a["above_floor"] and not b["above_floor"]:
        return {**base, "status": "unknown", "reason": "matches none of the five"}
    if not any(neg_wins):
        for member, source in priors:
            if member in members and all(_near_tie(v, member, cal[m]) for m, v in views.items()):
                return {**base, "status": "accept", "member": member, "prior": source}
    if a["above_floor"] != b["above_floor"]:
        why = "only one model clears the floor"
    elif a["member"] != b["member"]:
        why = f"models disagree (AdaFace {a['member']}, ArcFace {b['member']})"
    else:
        why = f"too close between {a['member']} and {a['second']}"
    return {**base, "status": "review", "member": a["member"], "reason": why}


# -- calibration ------------------------------------------------------------------------------

def group_of(key: str) -> str:
    """The shoot a face key belongs to: the Discord message id at the start of an inbox file name.

    Keys are "<post>/<file name>#<face>". A file name that doesn't start with a message id
    (a photo Charles put straight in a member folder) is its own group.
    """
    name = key.rsplit("#", 1)[0].rsplit("/", 1)[-1]
    head = name.split("-", 1)[0]
    return head if head.isdigit() and len(head) >= 15 else key.rsplit("#", 1)[0]


def own_and_other(gallery: Gallery, model: str, k: int = K, members=refs.MEMBERS) -> list[dict]:
    """For every face: its own member's top-k score and the best other member's, with its own shoot left out.

    Leaving the shoot out matters: a member post is a few shoots of near-identical frames,
    so without it every face scores as if it had a twin in the gallery.
    """
    labels = gallery.label_array()
    if not len(labels):
        return []
    groups = np.asarray([group_of(key) for key in gallery.keys], dtype=object)
    X = gallery.matrix(model)
    S = X @ X.T
    out = []
    for i in range(len(labels)):
        if labels[i] not in members:
            continue
        keep = groups != groups[i]
        scores = {}
        for m in members:
            sel = S[i, keep & (labels == m)]
            if sel.size:
                scores[m] = float(np.sort(sel)[::-1][:k].mean())
        if labels[i] not in scores:
            continue
        others = [s for m, s in scores.items() if m != labels[i]]
        if not others:
            continue
        out.append({"key": gallery.keys[i], "member": str(labels[i]), "own": scores[labels[i]], "other": max(others),
                    "other_member": max((s, m) for m, s in scores.items() if m != labels[i])[1]})
    return out


def calibrate(gallery: Gallery, members=refs.MEMBERS, k: int = K, buffer: float = CROSS_BUFFER,
              margin: float = MARGIN_FIXED, pct: float = OWN_PCT) -> dict:
    """Floor and margin per model from the trusted faces, by the #9 cross-member rule on top-k scores.

    For each trusted face (its own shoot left out): own = its member's top-k score, other = the
    best other member's top-k score. Per model, floor = the highest other + buffer: no face of
    one member has ever scored that high against another member. The margin stays at 0.25.

    The 828d0d1 rule also capped both at the 5th percentile of own (and of own - other). There
    the cap never bit. Here, with Charles's hard photos in the gallery, the 5th percentile drops
    under the cross-member line, and using it let most of Beta's faces through as Epsilon when Beta
    was left out of the gallery (member_left_out). So those numbers are reported, not used.
    Auto faces are left out, so one wrong auto guess can't move the line it was accepted under.
    """
    trusted = gallery.subset(sources=TRUSTED, labels=members)
    out = {}
    for model, _ in MODELS:
        rows = own_and_other(trusted, model, k, members)
        info = {"faces": len(rows), "own_p5": None, "margin_p5": None, "cross_member_max": None,
                "cross_member_p99": None, "cross_pair": None, "margin": margin}
        if len({r["member"] for r in rows}) < 2:
            info["floor"] = FLOOR_DEFAULT
        else:
            own = np.asarray([r["own"] for r in rows])
            other = np.asarray([r["other"] for r in rows])
            top = max(rows, key=lambda r: r["other"])
            cross = float(other.max())
            info.update(own_p5=round(float(np.percentile(own, pct)), 4),
                        margin_p5=round(float(np.percentile(own - other, pct)), 4),
                        cross_member_max=round(cross, 4), cross_member_p99=round(float(np.percentile(other, 99)), 4),
                        cross_pair=f"{top['member']} face {top['key']} scores {top['other_member']} {cross:.3f}",
                        floor=round(cross + buffer, 4))
        info["learn_floor"] = round(info["floor"] + LEARN_ABOVE_FLOOR, 4)
        info["learn_margin"] = LEARN_MARGIN
        out[model] = info
    return out


# -- evaluation ------------------------------------------------------------------------------

def _tally(rows: list[dict]) -> dict:
    n = len(rows)
    c = Counter(r["outcome"] for r in rows)
    return {"faces": n, "right": c["right"], "wrong": c["wrong"], "review": c["review"], "missed": c["missed"],
            "accuracy": round(100.0 * c["right"] / (c["right"] + c["wrong"]), 1) if c["right"] + c["wrong"] else None,
            "review_rate": round(100.0 * (c["review"] + c["missed"]) / n, 1) if n else None,
            "auto_rate": round(100.0 * (c["right"] + c["wrong"]) / n, 1) if n else None}


def _outcome(status: str, member, truth: str) -> str:
    if status == "accept":
        return "right" if member == truth else "wrong"
    if status in ("unknown", "not-group"):
        return "missed"   # matched none of the five: the photo goes to review as "not GROUP?"
    return "review"


def held_out(gallery: Gallery, frac: float = 0.2, seeds=(0, 1, 2, 3, 4), k: int = K, members=refs.MEMBERS) -> dict:
    """Hide frac of each member's trusted faces (whole shoots at a time), recalibrate on the rest, re-sort them.

    Runs the new rule (top-k, both models must agree) and the 828d0d1 rule (one AdaFace
    centroid per member) on the same hidden faces and the same visible gallery, for each seed.
    Faces too small to identify are left out of both. Returns the tallies summed over the seeds
    plus every wrong accept.
    """
    trusted = gallery.subset(sources=TRUSTED, labels=members)
    labels = list(trusted.labels)
    groups = [group_of(key) for key in trusted.keys]
    new_rows, old_rows, wrong = [], [], []
    for seed in seeds:
        hide = held_out_split(labels, frac, seed, groups)
        hidden = [trusted.keys[i] for i in sorted(hide)]
        visible = trusted.subset(drop_keys=hidden)
        cal = calibrate(visible, members, k)
        old = old_rule_calibrate(visible, members)
        for i in sorted(hide):
            face = {"width_px": 1e9, "ada_rgb": trusted.matrix("ada")[i], "arc": trusted.matrix("arc")[i]}
            truth = labels[i]
            d = decide_face(face, visible, cal, k, members=members)
            o = old_rule_decide(face, old)
            src = trusted.sources[i]
            new_rows.append({"outcome": _outcome(d["status"], d["member"], truth), "source": src})
            old_rows.append({"outcome": _outcome(o["status"], o["member"], truth), "source": src})
            if new_rows[-1]["outcome"] == "wrong":
                wrong.append(f"seed {seed}: {trusted.keys[i]} is {truth}, new rule said {d['member']}")
    by_source = {s: {"new": _tally([r for r in new_rows if r["source"] == s]),
                     "old": _tally([r for r in old_rows if r["source"] == s])}
                 for s in sorted({r["source"] for r in new_rows})}
    return {"new": _tally(new_rows), "old": _tally(old_rows), "by_source": by_source, "wrong_new": wrong,
            "seeds": len(seeds), "frac": frac}


def member_left_out(gallery: Gallery, k: int = K, members=refs.MEMBERS) -> dict:
    """The stand-in for strangers: take one member out of the gallery and sort her faces against the other four.

    Every accept is a false accept, since the right answer isn't in the gallery. Per left-out
    member: how many of her faces the new rule and the 828d0d1 rule accepted as someone else.
    """
    trusted = gallery.subset(sources=TRUSTED, labels=members)
    out = {}
    for m in members:
        rest = [x for x in members if x != m]
        visible = trusted.subset(labels=rest)
        mine = [i for i, lab in enumerate(trusted.labels) if lab == m]
        if not mine or len(set(visible.labels)) < 2:
            continue
        cal = calibrate(visible, rest, k)
        old = old_rule_calibrate(visible, rest)
        new_acc, old_acc = Counter(), Counter()
        for i in mine:
            face = {"width_px": 1e9, "ada_rgb": trusted.matrix("ada")[i], "arc": trusted.matrix("arc")[i]}
            d = decide_face(face, visible, cal, k, members=rest)
            o = old_rule_decide(face, old)
            if d["status"] == "accept":
                new_acc[d["member"]] += 1
            if o["status"] == "accept":
                old_acc[o["member"]] += 1
        out[m] = {"faces": len(mine), "new_false_accepts": sum(new_acc.values()), "new_as": dict(new_acc),
                  "old_false_accepts": sum(old_acc.values()), "old_as": dict(old_acc)}
    return out


# -- context priors ------------------------------------------------------------------------------

def photo_priors(post_member=None, caption_members=(), shoot_member=None) -> list[tuple[str, str]]:
    """Priors strongest first. A caption that names two or more members is a group hint, not a prior."""
    out = []
    if post_member:
        out.append((post_member, "post"))
    names = list(dict.fromkeys(caption_members))
    if len(names) == 1 and names[0] != post_member:
        out.append((names[0], "caption"))
    if shoot_member and shoot_member not in [m for m, _ in out]:
        out.append((shoot_member, "shoot"))
    return out


def decide_photo(rec: dict, gallery: Gallery, cal: dict, photo_key: str, post_member=None, caption_members=(),
                 shoot_member=None, k: int = K, members=refs.MEMBERS) -> dict:
    """Every face of one photo, then the photo outcome: matched, group, review or ignored.

    Faces are decided without priors first. A prior then only gets a say on faces still
    undecided, and never toward a member another face in the photo is already clearly.
    """
    faces = rec.get("faces") or []
    keys = [f"{photo_key}#{i}" for i in range(len(faces))]
    decisions = [decide_face(f, gallery, cal, k, exclude={keys[i]}, members=members) for i, f in enumerate(faces)]
    clear = {d["member"] for d in decisions if d["status"] == "accept"}
    priors = [(m, s) for m, s in photo_priors(post_member, caption_members, shoot_member) if m not in clear]
    if priors:
        for i, d in enumerate(decisions):
            if d["status"] == "review":
                decisions[i] = decide_face(faces[i], gallery, cal, k, exclude={keys[i]}, priors=priors, members=members)
    for i, d in enumerate(decisions):
        d["index"], d["key"], d["face"] = i, keys[i], faces[i]
    return photo_outcome(decisions, post_member)


def photo_outcome(decisions: list[dict], post_member=None) -> dict:
    acc = [d for d in decisions if d["status"] == "accept"]
    found = sorted({d["member"] for d in acc})
    out = {"decisions": decisions, "members": found, "flags": [], "via": "face", "reason": ""}
    out["guess"] = _photo_guess(decisions)
    if acc and all(d["prior"] for d in acc):
        out["via"] = "prior:" + acc[0]["prior"]
    if not decisions:
        out.update(photo="review", reason="no face")
    elif post_member and acc and post_member not in found:
        out.update(photo="review", reason=f"post says {post_member}, face says {', '.join(found)}")
        out["flags"].append(f"post says {post_member}")
    elif len(found) > 1:
        out["photo"] = "group"
    elif found:
        out["photo"] = "matched"
    elif any(d["status"] == "review" for d in decisions):
        big = max((d for d in decisions if d["status"] == "review"), key=lambda d: d["face"]["width_px"])
        out.update(photo="review", reason=big["reason"])
    elif post_member and any(d["status"] == "tiny" for d in decisions):
        # docs/issue-1-sorting.md: a face too small to identify keeps its post label
        out.update(photo="matched", members=[post_member], via="post label, face too small")
    elif any(d["status"] == "tiny" for d in decisions):
        out.update(photo="review", reason="too small")
    elif any(d["status"] == "not-group" for d in decisions):
        out.update(photo="ignored", reason="known not-GROUP face")
    elif len(decisions) == 1:
        why = f"post says {post_member}, face matches none of the five" if post_member else "only face is not GROUP"
        out.update(photo="review", reason=why)
    else:
        out.update(photo="ignored", reason="non-GROUP faces only")
    return out


def _photo_guess(decisions: list[dict]) -> tuple:
    """The model's best guess for the photo, recorded as model_guess: an accepted face, else the best AdaFace score."""
    acc = [d for d in decisions if d["status"] == "accept"]
    if acc:
        d = max(acc, key=lambda d: d["face"]["width_px"])
        return d["member"], d["guess"][1]
    scored = [d for d in decisions if d["guess"][0] is not None]
    if not scored:
        return None, None
    d = max(scored, key=lambda d: d["guess"][1])
    if d["status"] == "not-group":
        return NOT_GROUP, d["guess"][1]
    return d["guess"]


def sort_photos(items: list[dict], cache: dict, gallery: Gallery, cal: dict, k: int = K, members=refs.MEMBERS) -> dict:
    """Every photo, with shoot grouping. items: dicts with key, post_member, caption_members, message_id.

    cache: photo key -> extract record. Photos with no record yet are left out of the result.
    Pass 1 decides each photo on its own. Pass 2 lets a shoot (same Discord message) break a
    tie for an undecided photo, and flags a clear photo that disagrees with the rest of its shoot.
    The flag stays a flag: community archive posts often mix members in one message.
    """
    out = {}
    for it in items:
        rec = cache.get(it["key"])
        if rec is None:
            continue
        out[it["key"]] = decide_photo(rec, gallery, cal, it["key"], it.get("post_member"), it.get("caption_members", ()),
                                      None, k, members)
    shoots: dict[str, dict[str, str]] = {}
    for it in items:
        o = out.get(it["key"])
        mid = it.get("message_id")
        if not mid or o is None or o["photo"] != "matched" or o["via"] != "face":
            continue
        shoots.setdefault(mid, {})[it["key"]] = o["members"][0]
    for it in items:
        o = out.get(it["key"])
        mid = it.get("message_id")
        if not mid or o is None or mid not in shoots:
            continue
        others = Counter(m for key, m in shoots[mid].items() if key != it["key"])
        if len(others) != 1:
            continue
        member, n = next(iter(others.items()))
        if o["photo"] == "review" and any(d["status"] == "review" for d in o["decisions"]):
            again = decide_photo(cache[it["key"]], gallery, cal, it["key"], it.get("post_member"),
                                 it.get("caption_members", ()), member, k, members)
            if again["photo"] in ("matched", "group"):
                out[it["key"]] = again
        elif o["photo"] in ("matched", "group") and member not in o["members"] and n >= SHOOT_FLAG_MIN:
            o["flags"].append(f"shoot says {member}")
    return out


# -- learning ------------------------------------------------------------------------------

def learnable(outcomes: dict) -> list[tuple[str, str, dict]]:
    """(face key, member, face) for every face that cleared the learning bar on its own, with no prior's help."""
    out = []
    for o in outcomes.values():
        for d in o["decisions"]:
            if d["status"] == "accept" and d["strong"] and not d["prior"]:
                out.append((d["key"], d["member"], d["face"]))
    return out


def add_auto(gallery: Gallery, faces: list[tuple[str, str, dict]]) -> int:
    n = 0
    for key, member, face in faces:
        if gallery.add(key, member, AUTO, face["ada_rgb"], face["arc"]):
            n += 1
    return n


# -- the old one-centroid rule, for the held-out comparison -------------------------------------

OLD_FLOOR_PCT = 5.0
OLD_MARGIN_PCT = 5.0


def old_rule_calibrate(gallery: Gallery, members=refs.MEMBERS) -> dict:
    """The #9 vault rule on AdaFace centroids: floor and margin as run_vault_sort.calibrate computes them."""
    g = gallery.subset(sources=TRUSTED, labels=members)
    X = g.matrix("ada")
    labels = g.label_array()
    cents = {m: unit(X[labels == m].mean(axis=0)) for m in members if (labels == m).any()}
    own, marg = [], []
    for i, m in enumerate(labels):
        rest = (labels == m) & (np.arange(len(labels)) != i)
        c = dict(cents)
        if rest.any():
            c[m] = unit(X[rest].mean(axis=0))
        sims = {kk: float(X[i] @ v) for kk, v in c.items()}
        others = [s for kk, s in sims.items() if kk != m]
        own.append(sims[m])
        marg.append(sims[m] - (max(others) if others else -1.0))
    G = X @ X.T
    cross = G[labels[:, None] != labels[None, :]]
    cross_max = float(cross.max()) if cross.size else 0.0
    old_floor = float(np.percentile(own, OLD_FLOOR_PCT)) if own else 0.0
    old_marg = float(np.percentile(marg, OLD_MARGIN_PCT)) if marg else 0.0
    return {"centroids": cents, "floor": min(old_floor, cross_max + CROSS_BUFFER), "margin": min(old_marg, MARGIN_FIXED)}


def old_rule_decide(face: dict, rule: dict) -> dict:
    if face.get("width_px", 0) < sort_seeds.TINY_PX:
        return {"status": "tiny", "member": None}
    v = unit(face["ada_rgb"])
    sims = sorted(((m, float(v @ c)) for m, c in rule["centroids"].items()), key=lambda kv: -kv[1])
    best_m, best = sims[0]
    second = sims[1][1] if len(sims) > 1 else -1.0
    if best < rule["floor"]:
        return {"status": "unknown", "member": None}
    if best - second < rule["margin"]:
        return {"status": "review", "member": best_m}
    return {"status": "accept", "member": best_m}


def held_out_split(labels: list[str], frac: float = 0.2, seed: int = 0, groups=None) -> set[int]:
    """Indexes to hide: frac of each member's faces, chosen with a fixed seed.

    groups: optional group id per face (the Discord message). When given, whole groups are
    hidden together, so a face never gets matched against its own shoot.
    """
    rng = np.random.default_rng(seed)
    hide: set[int] = set()
    for m in sorted(set(labels)):
        idx = [i for i, lab in enumerate(labels) if lab == m]
        if groups is None:
            n = max(1, int(round(frac * len(idx))))
            hide.update(int(i) for i in rng.choice(idx, size=n, replace=False))
            continue
        units: dict = {}
        for i in idx:
            units.setdefault(groups[i] if groups[i] is not None else f"solo-{i}", []).append(i)
        order = list(units)
        rng.shuffle(order)
        want = max(1, int(round(frac * len(idx))))
        got = 0
        for u in order:
            if got >= want:
                break
            if len(idx) - got - len(units[u]) < 2:
                continue  # hiding this shoot would leave her with almost nothing to match against
            if got + len(units[u]) > want + 2 and got > 0:
                continue  # a big shoot that would overshoot the share; try a smaller one
            hide.update(units[u])
            got += len(units[u])
    return hide
