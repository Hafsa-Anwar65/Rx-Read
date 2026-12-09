"""Builds patient instructions in English, Roman Urdu and Urdu.

Generated from the structured schedule with fixed templates rather than by the
AI, so the wording is always consistent with what the app schedules - the
translation can never say "twice a day" while the reminders fire three times.
"""

from __future__ import annotations

import re

from .schemas import Instructions, Schedule

_UNIT = {
    # form: (english singular, english plural, roman urdu, urdu)
    "tablet": ("tablet", "tablets", "goli", "گولی"),
    "capsule": ("capsule", "capsules", "capsule", "کیپسول"),
    "syrup": ("dose", "doses", "khuraak", "خوراک"),
    "drops": ("drop", "drops", "qatra", "قطرہ"),
    "inhaler": ("puff", "puffs", "puff", "پف"),
    "sachet": ("sachet", "sachets", "sachet", "ساشے"),
    "injection": ("injection", "injections", "injection", "انجکشن"),
}
_APPLY_FORMS = ("cream",)
_SLOT = {
    "morning": ("in the morning", "subah", "صبح"),
    "afternoon": ("in the afternoon", "dopahar", "دوپہر"),
    "evening": ("in the evening", "shaam", "شام"),
    "night": ("at night", "raat", "رات"),
}
_FOOD = {
    "before": ("before food", "khanay se pehle", "کھانے سے پہلے"),
    "after": ("after food", "khanay ke baad", "کھانے کے بعد"),
    "with": ("with food", "khanay ke saath", "کھانے کے ساتھ"),
}


def _join(parts: list[str], word: str, comma: str = ", ") -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return comma.join(parts[:-1]) + f" {word} " + parts[-1]


def _amount(dose: str, form: str) -> tuple[str, str, str]:
    dose = (dose or "1").strip()
    # Doses that already carry a unit ("5 ml", "2 tsp", "1 / 0 / 1")
    if any(ch.isalpha() for ch in dose) or "/" in dose:
        roman = dose.replace("tsp", "chamach")
        urdu = dose.replace("tsp", "چمچ")
        return dose, roman, urdu
    sing, plur, ru, ur = _UNIT.get(form, ("dose", "doses", "khuraak", "خوراک"))
    en_unit = sing if dose in ("1", "½") else plur
    return f"{dose} {en_unit}", f"{dose} {ru}", f"{dose} {ur}"


def build_instructions(dose: str, form: str, schedule: Schedule, food: str, duration_days: int,
                       as_advised: bool = False) -> Instructions:
    en_amt, ru_amt, ur_amt = _amount(dose, form)
    slots = schedule.slots()
    apply = form in _APPLY_FORMS

    if slots:
        en_when = _join([_SLOT[s][0] for s in slots], "and")
        ru_when = _join([_SLOT[s][1] for s in slots], "aur") + " ko"
        ur_when = _join([_SLOT[s][2] for s in slots], "اور", comma="، ") + " کو"
    elif schedule.when_needed:
        en_when, ru_when, ur_when = "only when needed", "sirf zaroorat ke waqt", "صرف ضرورت کے وقت"
    elif as_advised:
        en_when, ru_when, ur_when = "as your doctor advised", "jaise doctor ne bataya", "جیسے ڈاکٹر نے بتایا"
    else:
        en_when, ru_when, ur_when = "(timing not clear)", "(waqt wazeh nahi)", "(وقت واضح نہیں)"

    if slots and schedule.when_needed:
        en_when += ", and extra only when needed"
        ru_when += ", aur zaroorat par"
        ur_when += "، اور ضرورت پر"

    if apply:   # creams / ointments: "apply", no tablet count
        en = [f"Apply on the skin {en_when}"]
        ru = [f"Jild par {ru_when}"]
        ur = [f"جلد پر {ur_when}"]
    else:
        en = [f"Take {en_amt} {en_when}"]
        ru = [f"{ru_amt} {ru_when}"]
        ur = [f"{ur_amt} {ur_when}"]

    if food in _FOOD:
        en.append(_FOOD[food][0])
        ru.append(_FOOD[food][1])
        ur.append(_FOOD[food][2])

    if duration_days:
        en.append(f"for {duration_days} day{'s' if duration_days != 1 else ''}")
        ru.append(f"{duration_days} din tak")
        ur.append(f"{duration_days} دن تک")

    return Instructions(
        en=", ".join(en) + ".",
        roman_urdu=", ".join(ru) + (" lagayein." if apply else " lein."),
        urdu="، ".join(ur) + (" لگائیں۔" if apply else " لیں۔"),
    )


def duration_question(name: str) -> Instructions:
    """Asked when the prescription doesn't say for how many days."""
    return Instructions(
        en=f"For how many days should you take {name}? It is not written on the prescription.",
        roman_urdu=f"{name} kitne din leni hai? Prescription par din nahi likhe.",
        urdu=f"{name} کتنے دن لینی ہے؟ نسخے پر دن نہیں لکھے۔",
    )


# Common tests on Pakistani prescriptions -> (English, Roman Urdu, Urdu). Matched as whole words.
_TESTS: list[tuple[str, tuple[str, str, str]]] = [
    (r"opg", ("OPG: an X-ray of the whole mouth and teeth", "OPG: poore munh aur daanton ka X-ray",
              "او پی جی: پورے منہ اور دانتوں کا ایکسرے")),
    (r"oct", ("OCT: a painless scan of the back of the eye", "OCT: aankh ke andar ka scan (dard nahi hota)",
              "او سی ٹی: آنکھ کے اندر کا اسکین")),
    (r"rnfl", ("RNFL: part of the eye scan that checks the eye nerve", "RNFL: aankh ki nas ko check karne wala scan",
               "آر این ایف ایل: آنکھ کی نس کا معائنہ")),
    (r"cbc", ("CBC: a basic blood test", "CBC: khoon ka aam test", "سی بی سی: خون کا عام ٹیسٹ")),
    (r"lfts?", ("LFT: a blood test for the liver", "LFT: jigar (liver) ka khoon ka test", "ایل ایف ٹی: جگر کا ٹیسٹ")),
    (r"rfts?", ("RFT: a blood test for the kidneys", "RFT: gurdon (kidney) ka khoon ka test", "آر ایف ٹی: گردوں کا ٹیسٹ")),
    (r"hba1c", ("HbA1c: average blood sugar over 3 months", "HbA1c: 3 mahine ki average sugar ka test",
                "ایچ بی اے ون سی: تین ماہ کی اوسط شوگر")),
    (r"ecg|ekg", ("ECG: a quick test of the heartbeat", "ECG: dil ki dharkan ka test", "ای سی جی: دل کی دھڑکن کا ٹیسٹ")),
    (r"usg|ultrasound", ("Ultrasound scan", "Ultrasound scan", "الٹراساؤنڈ")),
    (r"x[\s-]?ray|cxr", ("X-ray", "X-ray", "ایکسرے")),
    (r"urine (?:d/?r|re|routine)|urine", ("Urine test", "Peshab ka test", "پیشاب کا ٹیسٹ")),
]


def explain_advice(text: str, kind: str) -> Instructions | None:
    """Plain-language meaning of a test or referral, or None when we don't know it (never guessed)."""
    t = " " + text.lower() + " "
    found = [names for pattern, names in _TESTS if re.search(rf"(?<![a-z]){pattern}(?![a-z])", t)]
    if found:
        return Instructions(en=". ".join(f[0] for f in found) + ".",
                            roman_urdu=". ".join(f[1] for f in found) + ".",
                            urdu="۔ ".join(f[2] for f in found) + "۔")
    if kind == "referral":
        return Instructions(en=f"The doctor wants you to see: {text}.",
                            roman_urdu=f"Doctor chahte hain ke aap yahan dikhayein: {text}.",
                            urdu=f"ڈاکٹر چاہتے ہیں کہ آپ یہاں دکھائیں: {text}۔")
    return None
