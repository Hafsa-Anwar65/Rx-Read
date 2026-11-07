"""Rule-based parser for prescription dosing shorthand.

Dosing codes are a fixed vocabulary (1+0+1, BD, TDS, HS, SOS, AC/PC, x5/7 ...),
so plain code is more reliable here than an AI model. The model only has to
copy the text; this module decides what it means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schemas import Schedule

# ½ and 1/2 both mean half a tablet
_NUM = r"(?:\d+(?:\.\d+)?|½|1/2)"

# 1+0+1, 1-0-1, 1 + 1 + 1, ½+0+½, and four-slot 1+1+1+1
_SLOTS_4 = re.compile(rf"(?<![\d/])({_NUM})\s*[+\-]\s*({_NUM})\s*[+\-]\s*({_NUM})\s*[+\-]\s*({_NUM})(?![\d/])")
_SLOTS_3 = re.compile(rf"(?<![\d/])({_NUM})\s*[+\-]\s*({_NUM})\s*[+\-]\s*({_NUM})(?![\d/])")

# Durations: x 5/7 (days), 2/52 (weeks), 1/12 (months), "5 days", "1 week", "5 din"
_DUR_SLASH = re.compile(r"[x×*]?\s*(\d+)\s*/\s*(7|52|12)\b")
_DUR_WORDS = re.compile(r"(?:for|x|×|\*)?\s*(\d+)\s*(days?|d|din|weeks?|wks?|hafte?|months?|mahine?)\b", re.IGNORECASE)

# Frequency codes, checked on a normalised lower-case string
_FREQ_RULES: list[tuple[re.Pattern, tuple[str, ...]]] = [
    (re.compile(r"\b(qid|qds|four times|6\s*hourly|q6h)\b"), ("morning", "afternoon", "evening", "night")),
    (re.compile(r"\b(tds|tid|thrice|three times|8\s*hourly|q8h)\b"), ("morning", "afternoon", "night")),
    (re.compile(r"\b(bd|bid|twice|two times|12\s*hourly|q12h)\b"), ("morning", "night")),
    (re.compile(r"\b(od|qd|once daily|once a day|daily)\b"), ("morning",)),
]
_NIGHT = re.compile(r"\b(hs|qhs|at bedtime|bedtime|at night|raat)\b")
_MORNING_HINT = re.compile(r"\b(morning|subah|mane)\b")
_WHEN_NEEDED = re.compile(r"\b(sos|prn|as needed|when needed|when required|if needed|if required|zaroorat)\b")
_STAT = re.compile(r"\bstat\b")
_AS_ADVISED = re.compile(r"\b(as advised|as directed|as per doctor|as instructed|jaise bataya)\b")

_FOOD_BEFORE = re.compile(r"\b(ac|before (meals?|food|breakfast|eating)|empty stomach|khali pait|khane se pehle|khanay se pehle)\b")
_FOOD_AFTER = re.compile(r"\b(pc|after (meals?|food|breakfast|eating)|khane ke baad|khanay ke baad)\b")
_FOOD_WITH = re.compile(r"\b(with (meals?|food))\b")

_QUANTITY = re.compile(
    rf"({_NUM})\s*(tabs?|tablets?|caps?|capsules?|tsp|teaspoons?|tbsp|spoons?|ml|puffs?|drops?|sachets?)\b",
    re.IGNORECASE,
)


@dataclass
class DosingResult:
    schedule: Schedule = field(default_factory=Schedule)
    quantity: str = ""          # amount per dose, e.g. "1", "½", "5 ml"
    food: str = "unknown"
    duration_days: int = 0
    found_frequency: bool = False
    as_advised: bool = False    # "as advised": the doctor will explain; no fixed times
    notes: list[str] = field(default_factory=list)


def _normalise(text: str) -> str:
    t = text.lower()
    t = re.sub(r"(?<=[a-z])\.(?=[a-z\s]|$)", "", t)   # b.d. -> bd, p.c. -> pc
    t = re.sub(r"\b([ap])\s*/\s*c\b", r"\1c", t)       # p/c -> pc, a/c -> ac
    t = t.replace("1/2", "½")
    return re.sub(r"\s+", " ", t).strip()


def _num_value(token: str) -> float:
    if token in ("½", "1/2"):
        return 0.5
    return float(token)


def _fmt(value: float) -> str:
    if value == 0.5:
        return "½"
    return str(int(value)) if value == int(value) else str(value)


def parse_duration(text: str) -> int:
    t = _normalise(text).replace("½", "1/2")
    m = _DUR_SLASH.search(t)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        return n * {"7": 1, "52": 7, "12": 30}[unit]
    m = _DUR_WORDS.search(t)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        if unit.startswith(("w", "haft")):
            return n * 7
        if unit.startswith(("month", "mahin")):
            return n * 30
        return n
    return 0


def parse_dosing(text: str) -> DosingResult:
    result = DosingResult()
    if not text or not text.strip():
        return result

    t = _normalise(text)

    # Remove durations first so "5/7" is never read as a dose
    result.duration_days = parse_duration(t)
    t_wo_dur = _DUR_SLASH.sub(" ", t.replace("½", "1/2")).replace("1/2", "½")

    # 1) Slot notation like 1+0+1 (most common on Pakistani prescriptions)
    m4 = _SLOTS_4.search(t_wo_dur)
    m3 = None if m4 else _SLOTS_3.search(t_wo_dur)
    if m4 or m3:
        values = [_num_value(v) for v in (m4 or m3).groups()]
        names = ("morning", "afternoon", "evening", "night") if m4 else ("morning", "afternoon", "night")
        for name, val in zip(names, values):
            setattr(result.schedule, name, val > 0)
        non_zero = {v for v in values if v > 0}
        if len(non_zero) == 1:
            result.quantity = _fmt(non_zero.pop())
        elif non_zero:
            result.quantity = " / ".join(_fmt(v) for v in values)
            result.notes.append("Different amounts at different times: " + "+".join(_fmt(v) for v in values))
        result.found_frequency = any(values)

    # 2) Latin / English / Roman-Urdu frequency codes
    if not result.found_frequency:
        for pattern, slots in _FREQ_RULES:
            if pattern.search(t):
                for s in slots:
                    setattr(result.schedule, s, True)
                result.found_frequency = True
                break
        night = bool(_NIGHT.search(t))
        if night:
            # "OD HS" / "1 tab at night" means night only, not morning
            if result.schedule.slots() == ["morning"] and not _MORNING_HINT.search(t):
                result.schedule.morning = False
            result.schedule.night = True
            result.found_frequency = True
        elif not result.found_frequency and _MORNING_HINT.search(t):
            result.schedule.morning = True
            result.found_frequency = True

    if _WHEN_NEEDED.search(t):
        result.schedule.when_needed = True
        result.found_frequency = True
    if _AS_ADVISED.search(t) and not result.found_frequency:
        result.as_advised = True
        result.notes.append('Written "as advised". Ask your doctor or nurse how and when to take it')
    if _STAT.search(t):
        result.notes.append("Marked STAT: take one dose immediately")
        result.found_frequency = True

    # Food timing
    if _FOOD_BEFORE.search(t):
        result.food = "before"
    elif _FOOD_AFTER.search(t):
        result.food = "after"
    elif _FOOD_WITH.search(t):
        result.food = "with"

    # Amount per dose, when not already given by slot notation
    if not result.quantity:
        q = _QUANTITY.search(t)
        if q:
            unit = q.group(2).lower()
            amount = q.group(1)
            if unit.startswith(("tab", "cap")):
                result.quantity = amount
            else:
                unit = {"teaspoon": "tsp", "teaspoons": "tsp", "spoon": "tsp", "spoons": "tsp"}.get(unit, unit)
                if unit not in ("ml", "tsp", "tbsp"):
                    unit = unit.rstrip("s")
                    if amount not in ("1", "½"):
                        unit += "s"          # 2 puffs, 3 drops
                result.quantity = f"{amount} {unit}"

    return result
