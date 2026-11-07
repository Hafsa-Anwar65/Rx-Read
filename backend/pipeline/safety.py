"""Prescription-level safety checks, run after every medicine has been read.

These do NOT give medical advice and never change the schedule. They only add
"please confirm with your pharmacist" flags for patterns where a misread or a
mix-up is dangerous:

  * the same medicine listed twice
  * two or more medicines of the same type (e.g. two NSAID painkillers)
  * methotrexate written as a daily dose (it is usually taken once a WEEK)
  * medicines that commonly cause drowsiness (information only)
"""

from __future__ import annotations

import re

from .schemas import Medicine

# Medicine types where taking two at once is a common, risky mix-up
_SAME_TYPE = {
    "NSAID painkillers": ("ibuprofen", "diclofenac", "naproxen", "mefenamic", "celecoxib", "etoricoxib",
                          "ketorolac", "indomethacin", "piroxicam", "meloxicam", "aceclofenac"),
    "sleeping / anxiety medicines": ("alprazolam", "clonazepam", "diazepam", "lorazepam", "bromazepam", "zolpidem"),
    "blood thinners": ("apixaban", "rivaroxaban", "warfarin", "enoxaparin", "dabigatran"),
    "statins (cholesterol)": ("atorvastatin", "rosuvastatin", "simvastatin", "pravastatin"),
    "paracetamol-containing medicines": ("paracetamol", "acetaminophen"),
}

# Commonly cause drowsiness (as printed on their labels)
_DROWSY = ("alprazolam", "clonazepam", "diazepam", "lorazepam", "bromazepam", "zolpidem", "tramadol", "morphine",
           "codeine", "pregabalin", "gabapentin", "chlorpheniramine", "cyproheptadine", "hydroxyzine",
           "mirtazapine", "quetiapine", "olanzapine", "amitriptyline", "promethazine")

_WEEKLY_ONLY = ("methotrexate",)

_CONF = {"high": 2, "medium": 1, "low": 0}


def _key(m: Medicine) -> str:
    return re.sub(r"[^a-z+ ]", " ", f"{m.generic or ''} {m.name}".lower())


def _has(m: Medicine, words: tuple[str, ...]) -> bool:
    k = _key(m)
    return any(w in k for w in words)


def _flag(m: Medicine, text: str, review: bool = True) -> None:
    if text not in m.flags:
        m.flags.append(text)
    if review and _CONF[m.confidence] > _CONF["medium"]:
        m.confidence = "medium"


def check_prescription(medicines: list[Medicine]) -> list[Medicine]:
    # 1) same medicine twice
    seen: dict[str, Medicine] = {}
    for m in medicines:
        if not m.match.matched:
            continue
        k = m.name.lower()
        if k in seen:
            for x in (seen[k], m):
                _flag(x, f"{m.name} is listed more than once. Check with your pharmacist")
        else:
            seen[k] = m

    # 2) two or more of the same type
    for label, words in _SAME_TYPE.items():
        group = [m for m in medicines if m.match.matched and _has(m, words)]
        if len({g.name.lower() for g in group}) >= 2:
            names = ", ".join(dict.fromkeys(g.name for g in group))
            for g in group:
                _flag(g, f"More than one of the same type ({label}): {names}. Confirm with your pharmacist")

    # 3) weekly-only medicines written as a daily dose
    for m in medicines:
        if _has(m, _WEEKLY_ONLY) and m.schedule.slots():
            _flag(m, f"{m.name} is usually taken once a WEEK, not every day. "
                     "Confirm the dose with your doctor before taking it")

    # 4) drowsiness (information only, no review needed)
    for m in medicines:
        if m.match.matched and _has(m, _DROWSY):
            _flag(m, "May cause drowsiness. Avoid driving if you feel sleepy", review=False)

    return medicines
