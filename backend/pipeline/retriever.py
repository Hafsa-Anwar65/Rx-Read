"""Retrieval step: find the closest real medicines for a name the AI read.

Misread handwriting produces spelling errors ("Augmtn", "Pnadol"), not meaning
changes, so fuzzy string matching beats vector embeddings here. The list of
candidates is then handed to the verifier, which can only pick from it - so the
app never shows a medicine name that does not exist in the database.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "medicines.json"

_PREFIX = re.compile(r"^(tab|tabs|tablet|cap|caps|capsule|syp|syr|syrup|inj|injection|inh|inhaler|cr|cream|oint|ointment|susp|drops?|t|c|s)\.?\s+", re.IGNORECASE)
_STRENGTH = re.compile(r"\b\d+(\.\d+)?\s*(mg|g|mcg|ml|iu|%)?\b", re.IGNORECASE)
_NON_ALPHA = re.compile(r"[^a-z\s\-]")

_SALT = re.compile(r"\s+(sodium|potassium|hydrochloride|hcl|maleate|besylate|calcium|magnesium)$", re.IGNORECASE)

AUTO_ACCEPT_SCORE = 90.0   # above this, and clearly ahead of the runner-up, no AI check needed
CLEAR_LEAD = 12.0         # a close runner-up (e.g. Nexum vs Nexium) goes to the image-based second look


def normalise(name: str) -> str:
    t = name.strip().lower()
    t = _PREFIX.sub("", t)
    t = _STRENGTH.sub(" ", t)
    t = _NON_ALPHA.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


@dataclass
class Candidate:
    index: int          # position in the medicine list
    brand: str
    score: float        # 0-100


class MedicineIndex:
    def __init__(self, medicines: list[dict]):
        self.medicines = medicines
        self._keys: list[str] = []
        self._owner: list[int] = []
        for i, med in enumerate(medicines):
            for label in [med["brand"], *med.get("aliases", [])]:
                key = normalise(label)
                if key:
                    self._keys.append(key)
                    self._owner.append(i)

    def search(self, *queries: str, limit: int = 5) -> list[Candidate]:
        best: dict[int, float] = {}
        for q in queries:
            nq = normalise(q or "")
            if len(nq) < 2:
                continue
            hits = process.extract(nq, self._keys, scorer=_score, limit=limit * 3)
            for _key, score, pos in hits:
                owner = self._owner[pos]
                if score > best.get(owner, 0):
                    best[owner] = score
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        return [Candidate(i, self.medicines[i]["brand"], round(s, 1)) for i, s in ranked]

    def auto_accept(self, candidates: list[Candidate]) -> Candidate | None:
        """Return the top candidate if it is an unambiguous match."""
        if not candidates or candidates[0].score < AUTO_ACCEPT_SCORE:
            return None
        exact = candidates[0].score >= 99.5
        if exact and (len(candidates) == 1 or candidates[1].score < 99.5):
            return candidates[0]          # written exactly as in the database ("Panadol", not "Panadol Extra")
        if len(candidates) > 1 and candidates[0].score - candidates[1].score < CLEAR_LEAD:
            return None
        return candidates[0]


def _score(a: str, b: str, **kwargs) -> float:
    # ratio handles misspellings; token_set handles extra words like "forte"/"plus".
    # token_set is down-weighted so "Panadol" doesn't fully match "Panadol Extra".
    return max(fuzz.ratio(a, b, **kwargs), 0.9 * fuzz.token_set_ratio(a, b, **kwargs))


def add_generic_entries(medicines: list[dict]) -> list[dict]:
    """Doctors often write the generic name ("Paracetamol") instead of a brand
    ("Panadol"). Add one searchable entry per generic so those lines match too.
    The entry shows the generic name, exactly as the doctor wrote it, and lists
    the brands that contain it."""
    taken = {normalise(m["brand"]) for m in medicines}
    for m in medicines:
        taken.update(normalise(a) for a in m.get("aliases", []))
    generics: dict[str, dict] = {}
    for m in medicines:
        generic = (m.get("generic") or "").strip()
        # "Diclofenac sodium" is also findable as plain "Diclofenac", so the app
        # never adds a salt the doctor didn't write
        base = _SALT.sub("", generic).strip()
        for name in dict.fromkeys([generic, base]):
            key = normalise(name)
            if not key or key in taken:
                continue
            entry = generics.get(key)
            if entry is None:
                entry = generics[key] = {
                    "brand": name, "generic": name, "category": m.get("category", ""),
                    "purpose": m.get("purpose", ""), "forms": [], "aliases": [], "brands": [],
                }
            entry["brands"].append(m["brand"])
            for f in m.get("forms", []):
                if f not in entry["forms"]:
                    entry["forms"].append(f)
    return medicines + list(generics.values())


@lru_cache(maxsize=1)
def get_index() -> MedicineIndex:
    medicines = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return MedicineIndex(add_generic_entries(medicines))
