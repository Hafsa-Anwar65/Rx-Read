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
_HRLY = r"\s*(?:hourly|hrly|hrs?ly|hrs?|hours?|h)\b"
_FREQ_RULES: list[tuple[re.Pattern, tuple[str, ...]]] = [
    (re.compile(rf"\b(qid|qds|four times|4\s*times|6{_HRLY}|q6h)"), ("morning", "afternoon", "evening", "night")),
    (re.compile(rf"\b(tds|tid|thrice|three times|3\s*times|8{_HRLY}|q8h)"), ("morning", "afternoon", "night")),
    (re.compile(rf"\b(bd|bid|twice|two times|2\s*times|12{_HRLY}|q12h)"), ("morning", "night")),
    (re.compile(r"\b(od|qd|once daily|once a day|1\s*time a day|daily)\b"), ("morning",)),
]

# "1x4", "1 × 3", "2x2": AMOUNT times TIMES-PER-DAY (very common on Pakistani prescriptions).
# Not "x5d" / "x 5/7" (durations) and not "500mg x 2" style strengths.
_AMOUNT_X_TIMES = re.compile(r"(?<![\d/.])(½|\d)\s*[x×*]\s*([1-6])(?![\d/.])(?!\s*(?:d\b|days?|din|weeks?|wks?|months?|/))")
# "1 drop x4", "2 puffs x 2": the amount comes from the quantity, the times after the x
_UNIT_X_TIMES = re.compile(r"(drops?|tabs?|tablets?|caps?|puffs?|tsp|goli|golian)\s*[x×*]\s*([1-6])(?![\d/.])"
                           r"(?!\s*(?:d\b|days?|din|weeks?|wks?|months?|/))")
_TIMES_SLOTS = {1: ("morning",), 2: ("morning", "night"), 3: ("morning", "afternoon", "night"),
                4: ("morning", "afternoon", "evening", "night")}
_NIGHT = re.compile(r"\b(hs|qhs|at bedtime|bedtime|at night|raat|rat ko|sotay waqt|sote waqt|sone se pehle)\b|رات|سوتے وقت")
_MORNING_HINT = re.compile(r"\b(morning|subah|subha|sobah|mane|nashta|nashtay|breakfast)\b|صبح|ناشت")

# Times of day written as words (English, Roman Urdu, Urdu script). Pakistani doctors often write
# "subah shaam" (= morning + evening) or "صبح دوپہر شام" instead of a code.
_TIME_WORDS: list[tuple[str, re.Pattern]] = [
    ("morning", _MORNING_HINT),
    ("afternoon", re.compile(r"\b(afternoon|noon|lunch|dopahar|dopehar|dupehar|zuhr)\b|دوپہر")),
    ("evening", re.compile(r"\b(evening|shaam|sham|asr)\b|شام")),
    ("night", _NIGHT),
]
_WEEKLY = re.compile(r"\b(once a week|once weekly|weekly|per week|hafte mein ek|haftay mein ek|1\s*/\s*week)\b|ہفتے میں ایک")
_ALTERNATE = re.compile(r"\b(alternate days?|alt days?|eod|every other day|ek din chor ke|aik din chor kar)\b")
_TAPER = re.compile(r"\b(then|phir|thereafter|followed by)\b|پھر")
_CONTINUE = re.compile(r"^\s*(cont|continue|contd|same)\b")
_WHEN_NEEDED = re.compile(r"\b(sos|prn|as needed|when needed|when required|if needed|if required|zaroorat|zarurat|dard ho to|bukhar ho to)\b|ضرورت|درد ہو|بخار ہو")
_STAT = re.compile(r"\bstat\b")
_AS_ADVISED = re.compile(r"\b(as advised|as directed|as per doctor|as instructed|jaise bataya)\b")

_FOOD_BEFORE = re.compile(
    r"\b(ac|before (meals?|food|breakfast|eating)|empty stomach|khali pait|khaali pait|"
    r"khan[ae]y?\s*(se|say|sy)\s*pehl[ae]y?|nasht[ae]y?\s*(se|say|sy)\s*pehl[ae]y?)\b|کھانے سے پہلے|خالی پیٹ|ناشتے سے پہلے")
_FOOD_AFTER = re.compile(
    r"\b(pc|after (meals?|food|breakfast|eating)|"
    r"khan[ae]y?\s*(ke|k|kay|ky)\s*ba+d|nasht[ae]y?\s*(ke|k|kay|ky)\s*ba+d)\b|کھانے کے بعد|ناشتے کے بعد")
_FOOD_WITH = re.compile(r"\b(with (meals?|food))\b")

_QUANTITY = re.compile(
    rf"({_NUM})\s*(tabs?|tablets?|caps?|capsules?|tsp|teaspoons?|tbsp|spoons?|ml|puffs?|drops?|sachets?|"
    r"golia?n?|goli|chamm?ach|chamch|qatr[ae]y?)\b",
    re.IGNORECASE,
)
# Roman Urdu / Urdu number words before goli / chammach: "aadhi goli", "do chammach", "ایک گولی"
_URDU_NUMBERS = [(r"\b(aadhi|adhi|aadha|adha)\b|آدھی|آدھا", "½"), (r"\b(ek|aik|ik)\b|ایک", "1"),
                 (r"\b(do)\b(?=\s*(goli|golian|chamm?ach|chamch|qatr))|دو(?=\s)", "2"),
                 (r"\b(teen)\b|تین", "3")]


@dataclass
class DosingResult:
    schedule: Schedule = field(default_factory=Schedule)
    quantity: str = ""          # amount per dose, e.g. "1", "½", "5 ml"
    food: str = "unknown"
    duration_days: int = 0
    found_frequency: bool = False
    as_advised: bool = False    # "as advised": the doctor will explain; no fixed times
    not_daily: bool = False     # weekly / alternate days: daily reminders would be WRONG
    notes: list[str] = field(default_factory=list)


def _normalise(text: str) -> str:
    t = text.lower()
    t = re.sub(r"(?<=[a-z])\.(?=[a-z\s]|$)", "", t)   # b.d. -> bd, p.c. -> pc
    t = re.sub(r"\b([ap])\s*/\s*c\b", r"\1c", t)       # p/c -> pc, a/c -> ac
    t = t.replace("1/2", "½")
    t = t.replace("گولی", " goli ").replace("گولیاں", " golian ").replace("چمچ", " chammach ")
    if re.search(r"goli|chamm?ach|chamch|qatr", t):
        for pattern, digit in _URDU_NUMBERS:
            t = re.sub(pattern, f" {digit} ", t)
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

    # 1b) "1x4" = 1 dose, 4 times a day
    if not result.found_frequency:
        mx = _AMOUNT_X_TIMES.search(t_wo_dur) or _UNIT_X_TIMES.search(t_wo_dur)
        if mx:
            times = int(mx.group(2))
            for slot in _TIMES_SLOTS[min(times, 4)]:
                setattr(result.schedule, slot, True)
            if not result.quantity and mx.re is _AMOUNT_X_TIMES:
                result.quantity = mx.group(1)
            if times > 4:
                result.notes.append(f"Written {times} times a day: set the extra reminders yourself")
            result.found_frequency = True

    # 2) Latin / English / Roman-Urdu frequency codes
    if not result.found_frequency:
        for pattern, slots in _FREQ_RULES:
            if pattern.search(t):
                for s in slots:
                    setattr(result.schedule, s, True)
                result.found_frequency = True
                break
        words = [slot for slot, pattern in _TIME_WORDS if pattern.search(t)]
        if not result.found_frequency and len(words) >= 2:
            # "subah shaam", "صبح دوپہر شام": exactly the times that are named
            for slot in words:
                setattr(result.schedule, slot, True)
            result.found_frequency = True
        night = bool(_NIGHT.search(t))
        if result.found_frequency and len(words) >= 2:
            pass
        elif night:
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
    if _WEEKLY.search(t) or _ALTERNATE.search(t):
        kind = "once a WEEK" if _WEEKLY.search(t) else "on ALTERNATE days"
        result.not_daily = True
        result.schedule = Schedule(when_needed=result.schedule.when_needed)
        result.found_frequency = True
        result.notes.append(f"Taken {kind}, not every day. Set this reminder yourself and confirm the day with your doctor")
    if _TAPER.search(t) and (m3 or m4 or result.found_frequency):
        result.notes.append("The dose changes partway through (written: \"" + text.strip()[:60] + "\"). "
                            "The schedule shows the first part only. Check it with your pharmacist")
    if _CONTINUE.search(t) and not result.found_frequency:
        result.notes.append('Written "continue": keep taking it as before. Ask your doctor if unsure how')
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
            unit = {"goli": "tab", "golian": "tab", "golia": "tab", "chammach": "tsp", "chamach": "tsp",
                    "chamch": "tsp", "qatra": "drop", "qatre": "drops", "qatray": "drops"}.get(unit, unit)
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
