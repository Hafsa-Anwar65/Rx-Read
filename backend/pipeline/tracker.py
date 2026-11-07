"""Dose tracker: taken / skipped / missed, worked out from the log the phone keeps.

The app stores every tap ("taken" / "skipped") on the phone. It sends the
medicines plus that log to POST /tracker/summary and gets back:

  * today's doses with a status each (taken, skipped, missed, due now, upcoming)
  * per medicine: % taken, missed count, streak, doses left, next dose
  * a day-by-day history for a chart
  * a short summary sentence in English / Roman Urdu / Urdu

Nothing is stored on the server, so it works on Vercel with no database and
the patient's health data stays on their phone.

Dose times follow the same rule as the calendar: each time of day starts on
start_date, or the next day if that time had already passed when the schedule
was created.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from .calendar_ics import DEFAULT_SLOT_TIMES, _parse_time
from .schemas import Instructions, ScheduleItem

STATUS = ("taken", "skipped", "missed", "due", "upcoming")
_SLOT_RU = {"morning": "subah", "afternoon": "dopahar", "evening": "shaam", "night": "raat"}
_SLOT_UR = {"morning": "صبح", "afternoon": "دوپہر", "evening": "شام", "night": "رات"}
_SLOT_EN = {"morning": "morning", "afternoon": "afternoon", "evening": "evening", "night": "night"}
MAX_DAYS = 120          # an open-ended medicine is tracked for at most this many past days


# ------------------------------------------------------------------ request / response

class TrackedMedicine(ScheduleItem):
    start_date: str = Field(description="YYYY-MM-DD the schedule started (from /schedule)")
    created_at: str | None = Field(default=None, description="ISO time the schedule was created; doses "
                                   "earlier that day are not expected. Defaults to the start of start_date")


class DoseLog(BaseModel):
    medicine_id: int
    date: str                          # YYYY-MM-DD the dose was scheduled for
    slot: str                          # morning / afternoon / evening / night, or "when_needed"
    status: str = "taken"              # taken | skipped
    at: str | None = None              # ISO time of the tap (optional)


class TrackerRequest(BaseModel):
    medicines: list[TrackedMedicine]
    log: list[DoseLog] = Field(default_factory=list)
    timezone: str = "Asia/Karachi"
    slot_times: dict[str, str] | None = None
    grace_minutes: int = Field(default=120, ge=0, le=720,
                               description="a dose counts as missed this long after its time")
    history_days: int = Field(default=7, ge=1, le=60)
    now: str | None = Field(default=None, description="ISO time, for testing; defaults to the server clock")


class Dose(BaseModel):
    dose_id: str                       # "<medicine_id>|<date>|<slot>" - send back in the log
    medicine_id: int
    name: str
    date: str
    slot: str
    time: str
    status: str


class MedicineStats(BaseModel):
    id: int
    name: str
    expected_so_far: int
    taken: int
    skipped: int
    missed: int
    adherence_percent: int | None      # None until a dose was due
    streak_days: int                   # full days in a row with every dose taken
    doses_left: int | None             # None when the number of days is unknown
    next_dose: Dose | None
    as_needed_taken: int = 0           # SOS doses logged


class DaySummary(BaseModel):
    date: str
    expected: int
    taken: int
    missed: int
    skipped: int


class TrackerResponse(BaseModel):
    today: list[Dose]
    medicines: list[MedicineStats]
    history: list[DaySummary]
    overall_adherence_percent: int | None
    missed_recent: list[Dose]
    summary: Instructions


# ------------------------------------------------------------------ logic

def _dt(text: str, tz: ZoneInfo) -> datetime:
    d = datetime.fromisoformat(text)
    return d.replace(tzinfo=tz) if d.tzinfo is None else d.astimezone(tz)


def _expected_doses(med: TrackedMedicine, times: dict[str, str], tz: ZoneInfo, now: datetime):
    """All scheduled (slot, datetime) for this medicine, up to the end of its course or tomorrow."""
    start = date.fromisoformat(med.start_date)
    created = _dt(med.created_at, tz) if med.created_at else datetime(start.year, start.month, start.day, tzinfo=tz)
    out = []
    for slot in med.schedule.slots():
        h, m = _parse_time(times[slot])
        first = datetime(start.year, start.month, start.day, h, m, tzinfo=tz)
        if first < created:
            first += timedelta(days=1)
        if med.duration_days:
            count = med.duration_days
        else:   # open-ended: track up to tomorrow
            count = min(MAX_DAYS, max(0, (now.date() - first.date()).days + 2))
        for i in range(count):
            out.append((slot, first + timedelta(days=i)))
    return sorted(out, key=lambda x: x[1])


def build_tracker(req: TrackerRequest) -> TrackerResponse:
    try:
        tz = ZoneInfo(req.timezone)
    except Exception as exc:
        raise ValueError(f"Unknown timezone: {req.timezone}") from exc
    now = _dt(req.now, tz) if req.now else datetime.now(tz)
    times = {**DEFAULT_SLOT_TIMES, **(req.slot_times or {})}
    grace = timedelta(minutes=req.grace_minutes)

    logged: dict[tuple[int, str, str], str] = {}
    as_needed: dict[int, int] = {}
    for e in req.log:
        if e.slot == "when_needed":
            if e.status == "taken":
                as_needed[e.medicine_id] = as_needed.get(e.medicine_id, 0) + 1
            continue
        logged[(e.medicine_id, e.date, e.slot)] = e.status   # last tap wins

    today_list: list[Dose] = []
    all_doses: list[Dose] = []
    stats: list[MedicineStats] = []

    for med in req.medicines:
        doses = []
        for slot, when in _expected_doses(med, times, tz, now):
            d = when.date().isoformat()
            status = logged.get((med.id, d, slot))
            if status not in ("taken", "skipped"):
                status = "missed" if now > when + grace else "due" if now >= when else "upcoming"
            dose = Dose(dose_id=f"{med.id}|{d}|{slot}", medicine_id=med.id, name=med.name, date=d, slot=slot,
                        time=times[slot], status=status)
            doses.append((when, dose))
            all_doses.append(dose)
            if d == now.date().isoformat():
                today_list.append(dose)

        past = [x for _, x in doses if x.status in ("taken", "skipped", "missed")]
        taken = sum(x.status == "taken" for x in past)
        skipped = sum(x.status == "skipped" for x in past)
        missed = sum(x.status == "missed" for x in past)

        # streak: full days, newest first, where every dose was taken (today counts once it's complete)
        by_day: dict[str, list[Dose]] = {}
        for _, x in doses:
            by_day.setdefault(x.date, []).append(x)
        streak = 0
        for day in sorted(by_day, reverse=True):
            day_doses = by_day[day]
            if any(x.status in ("due", "upcoming") for x in day_doses):
                if day == now.date().isoformat():
                    continue          # today still in progress: doesn't break the streak
                break
            if all(x.status == "taken" for x in day_doses):
                streak += 1
            else:
                break

        upcoming = [(w, x) for w, x in doses if x.status in ("due", "upcoming")]
        stats.append(MedicineStats(
            id=med.id, name=med.name, expected_so_far=len(past), taken=taken, skipped=skipped, missed=missed,
            adherence_percent=round(100 * taken / len(past)) if past else None,
            streak_days=streak,
            doses_left=len(upcoming) if med.duration_days else None,
            next_dose=upcoming[0][1] if upcoming else None,
            as_needed_taken=as_needed.get(med.id, 0),
        ))

    # day-by-day history (oldest first) for a chart
    history = []
    for i in range(req.history_days - 1, -1, -1):
        d = (now.date() - timedelta(days=i)).isoformat()
        day = [x for x in all_doses if x.date == d]
        history.append(DaySummary(date=d, expected=len(day), taken=sum(x.status == "taken" for x in day),
                                  missed=sum(x.status == "missed" for x in day),
                                  skipped=sum(x.status == "skipped" for x in day)))

    past_all = [x for x in all_doses if x.status in ("taken", "skipped", "missed")]
    taken_all = sum(x.status == "taken" for x in past_all)
    overall = round(100 * taken_all / len(past_all)) if past_all else None
    cutoff = (now.date() - timedelta(days=2)).isoformat()
    missed_recent = [x for x in all_doses if x.status == "missed" and x.date >= cutoff]
    order = {"morning": 0, "afternoon": 1, "evening": 2, "night": 3}
    today_list.sort(key=lambda x: (order.get(x.slot, 9), x.name))

    return TrackerResponse(today=today_list, medicines=stats, history=history, overall_adherence_percent=overall,
                           missed_recent=missed_recent,
                           summary=_summary(taken_all, len(past_all), today_list, missed_recent))


def _summary(taken: int, total: int, today: list[Dose], missed: list[Dose]) -> Instructions:
    due = [x for x in today if x.status == "due"]
    if due:
        x = due[0]
        return Instructions(
            en=f"Time for your {_SLOT_EN[x.slot]} dose of {x.name}.",
            roman_urdu=f"{x.name} ki {_SLOT_RU[x.slot]} wali khuraak ka waqt ho gaya hai.",
            urdu=f"{x.name} کی {_SLOT_UR[x.slot]} والی خوراک کا وقت ہو گیا ہے۔",
        )
    if missed:
        x = missed[-1]
        return Instructions(
            en=f"You missed the {_SLOT_EN[x.slot]} dose of {x.name}. If unsure what to do, ask your pharmacist.",
            roman_urdu=f"{x.name} ki {_SLOT_RU[x.slot]} wali khuraak reh gayi. Samajh na aaye to pharmacist se poochein.",
            urdu=f"{x.name} کی {_SLOT_UR[x.slot]} والی خوراک رہ گئی۔ سمجھ نہ آئے تو فارماسسٹ سے پوچھیں۔",
        )
    if total:
        pct = round(100 * taken / total)
        return Instructions(
            en=f"You have taken {taken} of {total} doses ({pct}%). Keep it up!",
            roman_urdu=f"Aap ne {total} mein se {taken} khuraak li hain ({pct}%). Shabash, isi tarah jaari rakhein!",
            urdu=f"آپ نے {total} میں سے {taken} خوراکیں لی ہیں ({pct}%)۔ شاباش، اسی طرح جاری رکھیں!",
        )
    return Instructions(en="No doses due yet.", roman_urdu="Abhi koi khuraak baaqi nahi.",
                        urdu="ابھی کوئی خوراک باقی نہیں۔")
