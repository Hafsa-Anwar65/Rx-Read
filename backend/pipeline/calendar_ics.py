"""Turns a confirmed schedule into calendar events.

After the patient has checked the medicines and filled in the number of days,
the app sends them to POST /schedule. We return:
  * one .ics file with every dose time of every medicine (one tap adds all)
  * Google Calendar links per dose time (fallback, same as the app's old button)
  * end dates and refreshed instructions that now include the days

Each (medicine, time of day) becomes one repeating event with an alarm:
"Panadol, 1 tablet" every day at 08:00 for 5 days.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from .schemas import (CalendarLink, ScheduledMedicine, ScheduleItem, ScheduleRequest, ScheduleResponse)
from .translate import _amount, build_instructions

# Same defaults as the app (mobile/lib/config.dart -> slotTimes)
DEFAULT_SLOT_TIMES = {"morning": "08:00", "afternoon": "14:00", "evening": "18:00", "night": "21:30"}
_SLOT_LABEL = {"morning": "Morning", "afternoon": "Afternoon", "evening": "Evening", "night": "Night"}


def _parse_time(text: str) -> tuple[int, int]:
    h, m = text.strip().split(":")
    h, m = int(h), int(m)
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"Invalid time: {text}")
    return h, m


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> str:
    """iCalendar lines must be at most 75 bytes; longer ones continue with a space."""
    out, current = [], b""
    for ch in line:
        b = ch.encode("utf-8")
        if len(current) + len(b) > 74:
            out.append(current.decode("utf-8"))
            current = b" " + b
        else:
            current += b
    out.append(current.decode("utf-8"))
    return "\r\n".join(out)


def _vtimezone(tz_name: str, tz: ZoneInfo, when: datetime) -> list[str]:
    offset = when.astimezone(tz).utcoffset() or timedelta(0)
    sign = "+" if offset >= timedelta(0) else "-"
    total = abs(int(offset.total_seconds())) // 60
    off = f"{sign}{total // 60:02d}{total % 60:02d}"
    return [
        "BEGIN:VTIMEZONE", f"TZID:{tz_name}",
        "BEGIN:STANDARD", "DTSTART:19700101T000000", f"TZOFFSETFROM:{off}", f"TZOFFSETTO:{off}",
        f"TZNAME:{when.astimezone(tz).tzname() or tz_name}", "END:STANDARD",
        "END:VTIMEZONE",
    ]


def _amount_label(item: ScheduleItem) -> str:
    return _amount(item.dose, item.form)[0]     # "1 tablet", "2 tsp"


def build_schedule(req: ScheduleRequest, now: datetime | None = None) -> ScheduleResponse:
    try:
        tz = ZoneInfo(req.timezone)
    except Exception as exc:
        raise ValueError(f"Unknown timezone: {req.timezone}") from exc

    now = (now or datetime.now(tz)).astimezone(tz)
    start = date.fromisoformat(req.start_date) if req.start_date else now.date()
    times = {**DEFAULT_SLOT_TIMES, **(req.slot_times or {})}
    for slot in list(times):
        _parse_time(times[slot])   # validate early

    stamp = now.astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//RxRead//Dose reminders//EN",
             "CALSCALE:GREGORIAN", "METHOD:PUBLISH", "X-WR-CALNAME:RxRead medicines",
             *_vtimezone(req.timezone, tz, now)]

    scheduled: list[ScheduledMedicine] = []
    links: list[CalendarLink] = []
    missing: list[int] = []
    events = 0

    for item in req.medicines:
        instr = build_instructions(item.dose, item.form, item.schedule, item.food, item.duration_days)
        slots = item.schedule.slots()
        days = item.duration_days
        if slots and days == 0:
            missing.append(item.id)

        first_dates = []
        for slot in slots:
            h, m = _parse_time(times[slot])
            first = datetime(start.year, start.month, start.day, h, m, tzinfo=tz)
            if first < now:
                first += timedelta(days=1)   # today's time already passed: begin tomorrow
            first_dates.append(first.date())

            title = f"{item.name}, {_amount_label(item)}"
            details = f"{instr.en}\n{instr.roman_urdu}\n\nFrom RxRead. Confirm with your doctor or pharmacist."
            rrule = f"RRULE:FREQ=DAILY;COUNT={days}" if days else "RRULE:FREQ=DAILY"
            dt = first.strftime("%Y%m%dT%H%M%S")
            dt_end = (first + timedelta(minutes=15)).strftime("%Y%m%dT%H%M%S")

            lines += [
                "BEGIN:VEVENT",
                f"UID:{uuid.uuid4()}@rxread",
                f"DTSTAMP:{stamp}",
                f"DTSTART;TZID={req.timezone}:{dt}",
                f"DTEND;TZID={req.timezone}:{dt_end}",
                rrule,
                f"SUMMARY:{_escape(title)}",
                f"DESCRIPTION:{_escape(details)}",
                f"CATEGORIES:{_escape(_SLOT_LABEL[slot])}",
                "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_escape(title)}", "TRIGGER:PT0M", "END:VALARM",
                "END:VEVENT",
            ]
            events += 1

            g_end = (first + timedelta(minutes=15)).astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ")
            g_start = first.astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ")
            url = "https://calendar.google.com/calendar/render?" + urlencode({
                "action": "TEMPLATE", "text": title, "dates": f"{g_start}/{g_end}",
                "details": details, "recur": rrule, "ctz": req.timezone,
            })
            links.append(CalendarLink(medicine_id=item.id, name=item.name, slot=slot, time=times[slot], url=url))

        first_day = min(first_dates) if first_dates else start
        last_day = max(first_dates) + timedelta(days=days - 1) if (first_dates and days) else None
        scheduled.append(ScheduledMedicine(
            id=item.id, name=item.name, duration_days=days, start_date=first_day.isoformat(),
            end_date=last_day.isoformat() if last_day else None, instructions=instr,
        ))

    lines.append("END:VCALENDAR")
    ics = "\r\n".join(_fold(line) for line in lines) + "\r\n"
    return ScheduleResponse(medicines=scheduled, missing_duration=missing, events=events, ics=ics,
                            calendar_links=links)
