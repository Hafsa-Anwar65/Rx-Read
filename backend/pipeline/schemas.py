"""Data shapes shared by the whole pipeline.

Two groups:
  * what the AI is allowed to return (ExtractResult, VerifyResult) - kept small
    and literal so the model transcribes instead of "being creative"
  * what the API returns to the app (Medicine, ScanResponse) - built by our own
    code after rules, retrieval and validation have run
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Legibility = Literal["high", "medium", "low"]
Confidence = Literal["high", "medium", "low"]
Food = Literal["before", "after", "with", "any", "unknown"]
Form = Literal["tablet", "capsule", "syrup", "injection", "drops", "inhaler", "cream", "sachet", "other", "unknown"]


# ---------------------------------------------------------------- AI output

class RawItem(BaseModel):
    """One medicine line, as the vision model read it."""

    raw_text: str = Field(description="The full line exactly as written, character for character, including codes like 1+0+1, BD, PC, x5/7")
    name_guess: str = Field(description="The medicine brand name as best you can read it, without strength or Tab/Cap/Syp prefix")
    strength: str = Field(default="", description="Strength as written, e.g. 500mg, 625, 5ml. Empty if not written")
    form: Form = Field(default="unknown", description="tablet, capsule, syrup, injection, drops, inhaler, cream, sachet, other or unknown")
    dosage_as_written: str = Field(default="", description="Only the dosing / frequency / timing / food / duration part, copied exactly as written")
    # The model's own interpretation. Used only as a fallback and as a cross-check
    # against our rule-based parser - never trusted on its own.
    ai_dose_quantity: str = Field(default="", description="Amount per dose, e.g. 1, 1/2, 2 tsp, 5 ml")
    ai_morning: bool = False
    ai_afternoon: bool = False
    ai_evening: bool = False
    ai_night: bool = False
    ai_when_needed: bool = False
    ai_food: Food = "unknown"
    ai_duration_days: int = Field(default=0, description="0 if no duration is written")
    legibility: Legibility = Field(description="How clearly THIS line could be read")
    block: int = Field(default=0, description="Which separate prescription block on the page this line belongs to: "
                                              "0 = the first (top / left) block, 1 = the second, ...")


AdviceKind = Literal["test", "referral", "advice", "other"]


class RawAdvice(BaseModel):
    """Something the doctor wrote that is NOT a medicine: a test, a referral or an instruction."""

    text: str = Field(description="As written, e.g. 'Adv: OPG', 'OCT macula + RNFL', 'Orthodontic review (Dr X)'")
    kind: AdviceKind = Field(default="advice", description="test = lab test / scan / X-ray; referral = see another "
                                                           "doctor or clinic; advice = other instruction")
    block: int = 0


class ExtractResult(BaseModel):
    is_prescription: bool = Field(description="False if the image is not a medical prescription")
    blocks: int = Field(default=1, description="How many separate prescription blocks (different patients or visits, "
                                               "each with its own name/date box) are on the page")
    items: list[RawItem] = Field(default_factory=list)
    advice: list[RawAdvice] = Field(default_factory=list, description="Tests, referrals and instructions that are not "
                                                                       "medicines")
    shared_dosage_as_written: str = Field(
        default="",
        description="A duration or instruction written on its own line that applies to the whole prescription "
                    "(e.g. 'x 5 days'), copied exactly. Empty if there is none",
    )


class VerifyChoice(BaseModel):
    item_index: int
    choice: int = Field(default=-1, description="Index of the matching candidate, or -1 if none of the candidates "
                                                "match (ignored for items that are already matched)")
    dosage_reread: str = Field(default="", description="The dosing part of this line as you read it NOW in the "
                                                       "photo, copied exactly (e.g. '0+0+1 p/c'). Empty if not visible")
    reason: str = ""


class VerifyResult(BaseModel):
    choices: list[VerifyChoice] = Field(default_factory=list)


# ---------------------------------------------------------------- API output

class Schedule(BaseModel):
    morning: bool = False
    afternoon: bool = False
    evening: bool = False
    night: bool = False
    when_needed: bool = False

    def slots(self) -> list[str]:
        return [s for s in ("morning", "afternoon", "evening", "night") if getattr(self, s)]

    def times_per_day(self) -> int:
        return len(self.slots())


class MatchInfo(BaseModel):
    matched: bool
    score: float = 0.0
    method: Literal["exact", "fuzzy", "ai_verified", "none"] = "none"
    candidates: list[str] = Field(default_factory=list)


class Instructions(BaseModel):
    en: str
    roman_urdu: str
    urdu: str


class Medicine(BaseModel):
    id: int
    raw_text: str
    name: str
    generic: str = ""
    purpose: str = ""
    strength: str = ""
    form: str = "unknown"
    dose: str = "1"
    schedule: Schedule
    times_per_day: int
    food: Food = "unknown"
    duration_days: int = 0
    dosing_source: Literal["rules", "ai", "none"] = "none"
    match: MatchInfo
    confidence: Confidence
    flags: list[str] = Field(default_factory=list)
    instructions: Instructions
    # True when the prescription doesn't say for how many days. The app should
    # ask the patient (duration_question) before adding reminders / calendar events.
    ask_duration: bool = False
    duration_question: Instructions | None = None
    block: int = 0      # which prescription block on the page (only matters when the page has several)


class Advice(BaseModel):
    """A test, referral or instruction from the prescription (not a medicine, no reminders)."""

    text: str
    kind: AdviceKind = "advice"
    explanation: Instructions | None = None
    block: int = 0


class ScanResponse(BaseModel):
    ok: bool
    is_prescription: bool = True
    medicines: list[Medicine] = Field(default_factory=list)
    advice: list[Advice] = Field(default_factory=list)   # tests / referrals / instructions to show separately
    blocks: int = 1                                       # separate prescriptions on the page
    needs_review: bool = False
    ask_duration: bool = False   # True if any medicine needs the number of days from the patient
    attempts: int = 1
    message: str = ""
    disclaimer: str = (
        "This app explains what is written on your prescription. It does not give medical advice. "
        "Always confirm with your doctor or pharmacist, especially for items marked for review."
    )


# ---------------------------------------------------------------- schedule / calendar

class ScheduleItem(BaseModel):
    """One medicine as the app sends it back, after the patient filled in the days."""

    id: int
    name: str
    dose: str = "1"
    form: str = "unknown"
    schedule: Schedule
    food: Food = "unknown"
    duration_days: int = Field(default=0, ge=0, le=365)


class ScheduleRequest(BaseModel):
    medicines: list[ScheduleItem]
    start_date: str | None = Field(default=None, description="YYYY-MM-DD, defaults to today")
    timezone: str = "Asia/Karachi"
    slot_times: dict[str, str] | None = Field(
        default=None, description='Override reminder times, e.g. {"morning": "08:00", "night": "21:30"}')


class CalendarLink(BaseModel):
    medicine_id: int
    name: str
    slot: str
    time: str
    url: str


class ScheduledMedicine(BaseModel):
    id: int
    name: str
    duration_days: int
    start_date: str
    end_date: str | None          # None = no end (days still unknown)
    instructions: Instructions


class ScheduleResponse(BaseModel):
    medicines: list[ScheduledMedicine]
    missing_duration: list[int] = Field(default_factory=list, description="ids still without days; they repeat daily")
    events: int
    ics: str                      # whole calendar file; save as .ics and open to add everything at once
    calendar_links: list[CalendarLink]
