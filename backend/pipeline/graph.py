"""The accuracy pipeline, wired as a LangGraph state graph.

  preprocess -> extract -> parse_dosing -> retrieve -> verify -> validate
                   ^                                               |
                   +---- retry once with a stronger image pass <---+  (if any item is low confidence)

Each step can only make the result MORE careful: rules override the AI on
dosing codes, the database overrides the AI on names, and validation adds
review flags instead of hiding uncertainty.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .dosing import parse_dosing
from .llm import LLM, second_look_enabled
from .preprocess import preprocess
from .retriever import get_index
from .schemas import Advice, MatchInfo, Medicine, RawItem, Schedule, ScanResponse
from .safety import check_prescription
from .translate import build_instructions, duration_question, explain_advice

MAX_ATTEMPTS = 2
# Vercel stops a request at 60 s. After this many seconds no optional work (retry, second look) starts.
TIME_BUDGET = float(os.environ.get("SCAN_TIME_BUDGET", "35"))
log = logging.getLogger("rxread.graph")
_CONF_POINTS = {"high": 2, "medium": 1, "low": 0}


class ScanState(TypedDict, total=False):
    image_bytes: bytes
    attempt: int
    # per attempt
    prepared: Any
    is_prescription: bool
    raw_items: list[RawItem]
    shared_dosage: str
    work: list[dict]          # one dict per medicine, filled in step by step
    medicines: list[Medicine]
    # across attempts
    best: ScanResponse | None
    blurry: bool
    started: float
    advice: list
    blocks: int
    problems: list[str]
    skipped_second_look: bool


def build_graph(llm: LLM):
    index = get_index()

    def node_preprocess(state: ScanState) -> ScanState:
        attempt = state.get("attempt", 1)
        prepared = preprocess(state["image_bytes"], strong=attempt > 1)
        return {"prepared": prepared, "blurry": state.get("blurry", False) or prepared.blurry,
                "problems": state.get("problems") or prepared.problems or []}

    def node_extract(state: ScanState) -> ScanState:
        p = state["prepared"]
        strict = state.get("attempt", 1) > 1
        try:
            result = llm.extract(p.data, p.mime_type, strict=strict)
        except ValueError:      # the AI returned broken / incomplete JSON: ask once more, more carefully
            log.warning("unreadable AI answer, asking again")
            result = llm.extract(p.data, p.mime_type, strict=True)
        result.items = _clean_items(result.items)
        return {"is_prescription": result.is_prescription, "raw_items": result.items,
                "shared_dosage": result.shared_dosage_as_written,
                "advice": result.advice, "blocks": max(1, result.blocks,
                                                       1 + max([i.block for i in result.items] or [0]))}

    def node_parse_dosing(state: ScanState) -> ScanState:
        shared_text = (state.get("shared_dosage") or "").strip()
        shared = parse_dosing(shared_text) if shared_text else None
        work = []
        for item in state.get("raw_items", []):
            text = item.dosage_as_written or item.raw_text
            rules = parse_dosing(text)
            # A line like "x 5 days" under the whole list applies to every medicine
            # that has no duration / food instruction of its own.
            if shared and shared.duration_days and not rules.duration_days:
                rules.duration_days = shared.duration_days
                rules.notes.append(f'"{shared_text}" was written once for the whole prescription. '
                                   f"Applied {shared.duration_days} days to this medicine. Please check")
            if shared and shared.food != "unknown" and rules.food == "unknown":
                rules.food = shared.food
            ai_schedule = Schedule(morning=item.ai_morning, afternoon=item.ai_afternoon, evening=item.ai_evening,
                                   night=item.ai_night, when_needed=item.ai_when_needed)
            work.append({"item": item, "rules": rules, "ai_schedule": ai_schedule, "flags": list(rules.notes)})
        return {"work": work}

    def node_retrieve(state: ScanState) -> ScanState:
        for w in state["work"]:
            item: RawItem = w["item"]
            cands = index.search(item.name_guess, item.raw_text)
            w["candidates"] = cands
            w["accepted"] = index.auto_accept(cands)
            w["method"] = ("exact" if w["accepted"].score >= 99 else "fuzzy") if w["accepted"] else None
        return {"work": state["work"]}

    def node_verify(state: ScanState) -> ScanState:
        """Second look: the AI looks at the photo again, picks unclear names ONLY from real database
        candidates, and re-reads every dosage. A different reading of the dosage is flagged, never
        silently replaced. Without an image (SECOND_LOOK=0) only unclear names are checked, as text."""
        with_image = second_look_enabled()
        if with_image and time.monotonic() - state.get("started", time.monotonic()) > TIME_BUDGET:
            # running out of time: skip the photo double check, only resolve unclear names as text
            with_image = False
            state["skipped_second_look"] = True
        items = []
        for i, w in enumerate(state["work"]):
            entry = {"item_index": i, "written": w["item"].raw_text, "read_as": w["item"].name_guess,
                     "strength": w["item"].strength, "form": w["item"].form,
                     "dosage_as_read": w["item"].dosage_as_written}
            if w["accepted"] is None and w["candidates"]:
                entry["candidates"] = [
                    {"choice": n, "brand": c.brand, "generic": index.medicines[c.index]["generic"],
                     "forms": index.medicines[c.index]["forms"]}
                    for n, c in enumerate(w["candidates"])
                ]
            elif w["accepted"] is not None:
                entry["matched_to"] = w["accepted"].brand
            else:
                continue
            if with_image or "candidates" in entry:
                items.append(entry)
        if not items:
            return {"work": state["work"]}

        p = state["prepared"]
        try:
            result = llm.verify(items, image_bytes=p.data if with_image else None, mime_type=p.mime_type)
        except Exception:   # the second look is a bonus; never lose the first reading because of it
            if not with_image:
                raise
            for w in state["work"]:
                if w["accepted"] is None:
                    w["flags"].append("Could not double-check this line. Please check it against the paper")
            return {"work": state["work"]}

        for choice in result.choices:
            if not (0 <= choice.item_index < len(state["work"])):
                continue
            w = state["work"][choice.item_index]
            if w["accepted"] is None and 0 <= choice.choice < len(w["candidates"]):
                w["accepted"] = w["candidates"][choice.choice]
                w["method"] = "ai_verified"
            if with_image and choice.dosage_reread.strip():
                first = w["item"].dosage_as_written or w["item"].raw_text
                if _dosing_differs(w["rules"], parse_dosing(choice.dosage_reread)):
                    w["dosage_conflict"] = (first, choice.dosage_reread.strip())
        return {"work": state["work"], "skipped_second_look": state.get("skipped_second_look", False)}

    def node_validate(state: ScanState) -> ScanState:
        medicines = []
        for i, w in enumerate(state["work"]):
            medicines.append(_build_medicine(i, w, index))
        blocks = state.get("blocks", 1) or 1
        if blocks > 1:
            # several patients / visits on one page: never let medicines from different blocks blend together
            for m in medicines:
                m.flags.append(f"This page has {blocks} separate prescriptions. This medicine is in block "
                               f"{m.block + 1} (counting from the top). Make sure it is yours")
                if m.confidence == "high":
                    m.confidence = "medium"
        by_block: dict[int, list] = {}
        for m in medicines:
            by_block.setdefault(m.block, []).append(m)
        for group in by_block.values():       # safety checks only within one patient's prescription
            check_prescription(group)
        advice = [Advice(text=a.text.strip(), kind=a.kind, block=a.block,
                         explanation=explain_advice(a.text, a.kind))
                  for a in state.get("advice") or [] if a.text.strip()]
        photo_notes = list(state.get("problems") or [])
        if state.get("blurry"):
            photo_notes.append("Photo looks blurry, retake it for better accuracy")
        if state.get("skipped_second_look"):
            photo_notes.append("The AI was slow, so the second check was skipped. Please compare with the paper")
        for m in medicines:
            for note in photo_notes:
                if note not in m.flags:
                    m.flags.append(note)
            if photo_notes and m.confidence == "high" and state.get("skipped_second_look"):
                m.confidence = "medium"
        response = ScanResponse(
            ok=True,
            is_prescription=state.get("is_prescription", True),
            medicines=medicines,
            advice=advice,
            blocks=blocks,
            message="" if medicines else "No medicines on this prescription, only tests / advice (shown below)",
            needs_review=any(m.confidence != "high" for m in medicines),
            ask_duration=any(m.ask_duration for m in medicines),
            attempts=state.get("attempt", 1),
        )
        best = state.get("best")
        if best is None or _quality(response) > _quality(best):
            best = response
        best.attempts = state.get("attempt", 1)
        return {"medicines": medicines, "best": best}

    def node_retry(state: ScanState) -> ScanState:
        return {"attempt": state.get("attempt", 1) + 1}

    def decide(state: ScanState) -> str:
        if not state.get("is_prescription", True):
            return "done"
        meds = state.get("medicines", [])
        nothing_read = not meds and not state.get("advice")
        needs_retry = nothing_read or any(m.confidence == "low" for m in meds)
        in_time = time.monotonic() - state.get("started", time.monotonic()) < TIME_BUDGET
        if needs_retry and in_time and state.get("attempt", 1) < MAX_ATTEMPTS:
            return "retry"
        return "done"

    g = StateGraph(ScanState)
    g.add_node("preprocess", node_preprocess)
    g.add_node("extract", node_extract)
    g.add_node("parse_dosing", node_parse_dosing)
    g.add_node("retrieve", node_retrieve)
    g.add_node("verify", node_verify)
    g.add_node("validate", node_validate)
    g.add_node("retry", node_retry)
    g.add_edge(START, "preprocess")
    g.add_edge("preprocess", "extract")
    g.add_edge("extract", "parse_dosing")
    g.add_edge("parse_dosing", "retrieve")
    g.add_edge("retrieve", "verify")
    g.add_edge("verify", "validate")
    g.add_conditional_edges("validate", decide, {"retry": "retry", "done": END})
    g.add_edge("retry", "preprocess")
    return g.compile()


def _dosing_differs(first, second) -> bool:
    """True when two readings of the same dosage would give a different schedule."""
    if not second.found_frequency and not second.as_advised:
        return False                      # the re-read found nothing usable: nothing to compare
    if first.schedule.slots() != second.schedule.slots() or first.schedule.when_needed != second.schedule.when_needed:
        return True
    if "unknown" not in (first.food, second.food) and first.food != second.food:
        return True
    if first.duration_days and second.duration_days and first.duration_days != second.duration_days:
        return True
    return False


def _quality(resp: ScanResponse) -> float:
    if not resp.medicines:
        return -1.0 + 0.01 * len(resp.advice)     # advice-only beats an empty reading
    return sum(_CONF_POINTS[m.confidence] for m in resp.medicines) / len(resp.medicines) + 0.01 * len(resp.medicines)


def _build_medicine(i: int, w: dict, index) -> Medicine:
    item: RawItem = w["item"]
    rules = w["rules"]
    flags: list[str] = w["flags"]
    accepted = w["accepted"]
    conf_cap = "high"

    def cap(level: str):
        nonlocal conf_cap
        if _CONF_POINTS[level] < _CONF_POINTS[conf_cap]:
            conf_cap = level

    # ---- name
    if accepted:
        med = index.medicines[accepted.index]
        name, generic, purpose = med["brand"], med["generic"], med["purpose"]
        match = MatchInfo(matched=True, score=accepted.score, method=w["method"],
                          candidates=[c.brand for c in w["candidates"]])
        if w["method"] == "ai_verified":
            cap("medium")
            flags.append(f'Read as "{item.name_guess}", matched to {name}. Please check')
        if item.form not in ("unknown", "other") and med["forms"] and not any(item.form in f for f in med["forms"]):
            cap("medium")
            flags.append(f"Written as {item.form}, but {name} is usually a {' / '.join(med['forms'])}")
    else:
        name, generic, purpose = item.name_guess or item.raw_text, "", ""
        match = MatchInfo(matched=False, candidates=[c.brand for c in w["candidates"]])
        cap("low")
        flags.append("Medicine name not recognised. Confirm with your pharmacist")

    # ---- dosing: rules first, AI only as fallback
    ai_sched: Schedule = w["ai_schedule"]
    if rules.not_daily:
        # weekly / alternate days: never turn this into daily reminders, whatever the AI thought
        schedule, source = rules.schedule, "rules"
        cap("medium")
    elif rules.found_frequency:
        schedule, source = rules.schedule, "rules"
        if (ai_sched.slots() or ai_sched.when_needed) and (
            ai_sched.slots() != schedule.slots() or ai_sched.when_needed != schedule.when_needed
        ):
            cap("medium")
            flags.append("Timing could be read two ways. Please check the schedule")
    elif ai_sched.slots() or ai_sched.when_needed:
        schedule, source = ai_sched, "ai"
        cap("medium")
        flags.append("Timing was interpreted by AI. Please double-check")
    elif rules.as_advised:
        schedule, source = Schedule(), "rules"
        cap("medium")          # nothing to schedule, but the patient must ask - review it
    else:
        schedule, source = Schedule(), "none"
        cap("low")
        flags.append("No timing found for this medicine")

    if w.get("dosage_conflict"):
        first, second = w["dosage_conflict"]
        cap("medium")
        flags.append(f'The timing could be "{first}" or "{second}". Check it against the paper before starting')

    food = rules.food if rules.food != "unknown" else item.ai_food
    duration = rules.duration_days or item.ai_duration_days
    dose = rules.quantity or item.ai_dose_quantity or "1"

    if item.legibility == "low":
        cap("low")
        flags.append("Handwriting was hard to read")
    elif item.legibility == "medium":
        cap("medium")

    ask_duration = duration == 0 and bool(schedule.slots())
    if ask_duration:
        flags.append("Number of days is not written. Enter it, or ask your doctor")

    form = item.form
    if form in ("unknown", "other") and accepted:
        forms = index.medicines[accepted.index]["forms"]
        form = forms[0] if len(forms) == 1 else form

    return Medicine(
        id=i,
        raw_text=item.raw_text,
        name=name,
        generic=generic,
        purpose=purpose,
        strength=item.strength,
        form=form,
        dose=dose,
        schedule=schedule,
        times_per_day=schedule.times_per_day(),
        food=food,
        duration_days=duration,
        dosing_source=source,
        match=match,
        confidence=conf_cap,
        flags=flags,
        instructions=build_instructions(dose, form, schedule, food, duration, as_advised=rules.as_advised),
        ask_duration=ask_duration,
        block=item.block,
        duration_question=duration_question(name) if ask_duration else None,
    )


def _clean_items(items: list[RawItem]) -> list[RawItem]:
    """Drop empty lines and lines the AI returned twice."""
    seen, out = set(), []
    for it in items:
        key = " ".join((it.raw_text or it.name_guess).lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def run_scan(image_bytes: bytes, llm: LLM) -> ScanResponse:
    graph = build_graph(llm)
    try:
        final = graph.invoke({"image_bytes": image_bytes, "attempt": 1, "best": None, "started": time.monotonic()})
    except ValueError as exc:
        if "image" in str(exc).lower() or "photo" in str(exc).lower():
            return ScanResponse(ok=False, message=str(exc))
        raise
    best: ScanResponse | None = final.get("best")
    if not final.get("is_prescription", True):
        return ScanResponse(ok=False, is_prescription=False,
                            message="This doesn't look like a prescription. Please take a clear photo of the prescription.")
    if best is not None and not best.medicines and best.advice:
        return best                       # a valid prescription with only tests / referrals
    if best is None or not best.medicines:
        return ScanResponse(ok=False, message="No medicines could be read. Try a clearer, well-lit photo.",
                            attempts=final.get("attempt", 1))
    return best
