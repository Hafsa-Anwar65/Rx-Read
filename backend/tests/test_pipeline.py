"""Run with:  cd backend && python -m pytest -q"""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from pipeline.dosing import parse_dosing
from pipeline.graph import run_scan
from pipeline.llm import FakeLLM
from pipeline.retriever import get_index
from pipeline.schemas import RawItem


def image_bytes() -> bytes:
    img = np.full((800, 600, 3), 255, np.uint8)
    cv2.putText(img, "Rx", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    return cv2.imencode(".jpg", img)[1].tobytes()


# ------------------------------------------------------------- dosing rules

@pytest.mark.parametrize("text, slots, food, days", [
    ("1+0+1 PC x 5/7", ["morning", "night"], "after", 5),
    ("1-1-1 after meals", ["morning", "afternoon", "night"], "after", 0),
    ("0+0+1", ["night"], "unknown", 0),
    ("1+1+1+1", ["morning", "afternoon", "evening", "night"], "unknown", 0),
    ("BD x 7 days", ["morning", "night"], "unknown", 7),
    ("b.d. a.c.", ["morning", "night"], "before", 0),
    ("TDS for 1 week", ["morning", "afternoon", "night"], "unknown", 7),
    ("OD AC x 2/52", ["morning"], "before", 14),
    ("1 tab HS", ["night"], "unknown", 0),
    ("OD at night x 1/12", ["night"], "unknown", 30),
    ("QID", ["morning", "afternoon", "evening", "night"], "unknown", 0),
    ("khanay ke baad subah", ["morning"], "after", 0),
])
def test_dosing_codes(text, slots, food, days):
    r = parse_dosing(text)
    assert r.found_frequency
    assert r.schedule.slots() == slots
    assert r.food == food
    assert r.duration_days == days


def test_sos_only_when_needed():
    r = parse_dosing("1 tab SOS for pain")
    assert r.schedule.when_needed and r.schedule.slots() == []
    assert r.quantity == "1"


def test_half_tablet_and_mixed_amounts():
    assert parse_dosing("½+0+½").quantity == "½"
    r = parse_dosing("1+0+½")
    assert r.schedule.slots() == ["morning", "night"]
    assert any("Different amounts" in n for n in r.notes)


def test_duration_is_not_read_as_a_dose():
    r = parse_dosing("x 5/7")
    assert r.duration_days == 5 and not r.schedule.slots()


def test_syrup_quantity():
    assert parse_dosing("2 tsp TDS").quantity == "2 tsp"
    assert parse_dosing("5 ml BD").quantity == "5 ml"


def test_nothing_found():
    assert not parse_dosing("as advised").found_frequency


# ------------------------------------------------------------- retrieval

def test_retrieval_auto_accepts_clear_matches_only():
    ix = get_index()
    assert ix.auto_accept(ix.search("Pnadol")).brand == "Panadol"
    assert ix.auto_accept(ix.search("Tab Risek 20mg")).brand == "Risek"
    assert ix.auto_accept(ix.search("Augmtn")) is None          # ambiguous -> AI verifier
    assert ix.search("Augmtn")[0].brand == "Augmentin"
    assert ix.auto_accept(ix.search("Xyzzol")) is None


# ------------------------------------------------------------- full pipeline

def item(**kw) -> RawItem:
    base = dict(raw_text="Tab Panadol 1+0+1", name_guess="Panadol", form="tablet",
                dosage_as_written="1+0+1", ai_morning=True, ai_night=True, legibility="high")
    base.update(kw)
    return RawItem(**base)


def test_clean_prescription_is_high_confidence_in_one_attempt():
    llm = FakeLLM(items=[item()])
    resp = run_scan(image_bytes(), llm)
    m = resp.medicines[0]
    assert resp.ok and m.confidence == "high" and not resp.needs_review
    assert resp.attempts == 1 and llm.extract_calls == 1 and llm.verify_calls == 0
    assert m.instructions.roman_urdu.startswith("1 goli subah aur raat ko")


def test_unknown_medicine_triggers_retry_and_is_flagged():
    bad = item(raw_text="Tab Xyzzol 1+0+1", name_guess="Xyzzol", legibility="low")
    llm = FakeLLM(items=[bad], verify_choice=-1)
    resp = run_scan(image_bytes(), llm)
    m = resp.medicines[0]
    assert llm.extract_calls == 2                     # retried once with the strong image pass
    assert m.confidence == "low" and not m.match.matched
    assert any("not recognised" in f for f in m.flags)
    assert resp.needs_review


def test_retry_keeps_the_better_reading():
    first = item(raw_text="Tab ??? 1+0+1", name_guess="Qqqq", legibility="low")
    second = item()
    llm = FakeLLM(items=[first], strict_items=[second], verify_choice=-1)
    resp = run_scan(image_bytes(), llm)
    assert resp.attempts == 2
    assert resp.medicines[0].name == "Panadol" and resp.medicines[0].confidence == "high"


def test_verifier_can_only_pick_real_candidates():
    llm = FakeLLM(items=[item(raw_text="Tab Augmtn 625 BD", name_guess="Augmtn", dosage_as_written="BD")], verify_choice=0)
    m = run_scan(image_bytes(), llm).medicines[0]
    assert m.name == "Augmentin" and m.match.method == "ai_verified" and m.confidence == "medium"


def test_rules_override_ai_and_flag_disagreement():
    # AI thinks morning only, rules read 1+0+1 = morning + night
    llm = FakeLLM(items=[item(ai_night=False)])
    m = run_scan(image_bytes(), llm).medicines[0]
    assert m.schedule.slots() == ["morning", "night"] and m.dosing_source == "rules"
    assert m.confidence == "medium"
    assert any("two ways" in f for f in m.flags)


def test_ai_fallback_when_rules_find_nothing():
    llm = FakeLLM(items=[item(dosage_as_written="as directed", raw_text="Tab Panadol as directed")])
    m = run_scan(image_bytes(), llm).medicines[0]
    assert m.dosing_source == "ai" and m.confidence == "medium"


def test_form_mismatch_is_flagged():
    llm = FakeLLM(items=[item(form="syrup", raw_text="Syp Risek 1+0+1", name_guess="Risek")])
    m = run_scan(image_bytes(), llm).medicines[0]
    assert m.confidence == "medium" and any("usually a capsule" in f for f in m.flags)


def test_not_a_prescription():
    resp = run_scan(image_bytes(), FakeLLM(items=[], is_prescription=False))
    assert not resp.ok and not resp.is_prescription


# ------------------------------------------------------------- API

client = TestClient(app)


def test_health_and_demo():
    assert client.get("/health").json()["status"] == "ok"
    demo = client.get("/demo").json()
    assert demo["ok"] and len(demo["medicines"]) == 4


def test_scan_rejects_bad_uploads():
    assert client.post("/scan", files={"file": ("x.jpg", b"", "image/jpeg")}).status_code == 400
    big = b"0" * (4 * 1024 * 1024 + 1)
    assert client.post("/scan", files={"file": ("x.jpg", big, "image/jpeg")}).status_code == 413
    assert client.post("/scan", files={"file": ("x.pdf", b"%PDF", "application/pdf")}).status_code == 415


def test_scan_without_api_key_gives_clear_error(monkeypatch):
    import app as app_module
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app_module._llm = None
    r = client.post("/scan", files={"file": ("x.jpg", image_bytes(), "image/jpeg")})
    assert r.status_code == 503


def test_scan_with_fake_llm(monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "get_llm", lambda: FakeLLM())
    r = client.post("/scan", files={"file": ("x.jpg", image_bytes(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["ok"]


def test_medicine_search():
    assert client.get("/medicines/search", params={"q": "glucofag"}).json()[0]["brand"] == "Glucophage"


# ------------------------------------------- generic-name prescription (sample 1)
# Handwritten sample: generic names, "p/c", and "x 5 days" written once under the list.

GENERIC_SAMPLE = [
    RawItem(raw_text="Tab Paracetamol 500mg 1+0+1", name_guess="Paracetamol", strength="500mg", form="tablet",
            dosage_as_written="1+0+1", ai_morning=True, ai_night=True, legibility="high"),
    RawItem(raw_text="Tab Ibuprofen 400mg 1+0+1 p/c", name_guess="Ibuprofen", strength="400mg", form="tablet",
            dosage_as_written="1+0+1 p/c", ai_morning=True, ai_night=True, ai_food="after", legibility="high"),
    RawItem(raw_text="Tab Diclofenac 50mg 0+0+1", name_guess="Diclofenac", strength="50mg", form="tablet",
            dosage_as_written="0+0+1", ai_night=True, legibility="high"),
    RawItem(raw_text="Tab Naproxen 250mg 1+0+1", name_guess="Naproxen", strength="250mg", form="tablet",
            dosage_as_written="1+0+1", ai_morning=True, ai_night=True, legibility="high"),
    RawItem(raw_text="Cap Mefenamic acid 250mg SOS", name_guess="Mefenamic acid", strength="250mg", form="capsule",
            dosage_as_written="SOS", ai_when_needed=True, legibility="high"),
]


@pytest.mark.parametrize("written, expected", [
    ("Paracetamol", "Paracetamol"), ("Ibuprofen", "Ibuprofen"), ("Diclofenac", "Diclofenac"),
    ("Naproxen", "Naproxen"), ("Mefenamic acid", "Mefenamic Acid"), ("Paracetmol", "Paracetamol"),
])
def test_generic_names_match(written, expected):
    index = get_index()
    accepted = index.auto_accept(index.search(written))
    assert accepted is not None and accepted.brand.lower() == expected.lower()


def test_mefenamic_acid_is_not_folic_acid():
    top = get_index().search("Mefenamic acid")[0]
    assert "folic" not in top.brand.lower()


@pytest.mark.parametrize("text, food", [("1+0+1 p/c", "after"), ("1+0+1 a/c", "before"), ("OD P / C", "after")])
def test_slash_food_codes(text, food):
    assert parse_dosing(text).food == food


def test_generic_sample_end_to_end():
    llm = FakeLLM(items=GENERIC_SAMPLE, shared_dosage="x 5 days")
    resp = run_scan(image_bytes(), llm)
    assert resp.ok
    names = [m.name.lower() for m in resp.medicines]
    assert names == ["paracetamol", "ibuprofen", "diclofenac", "naproxen", "mefenamic acid"]
    assert all(m.match.matched for m in resp.medicines)
    assert all(m.duration_days == 5 for m in resp.medicines)
    assert all(any("whole prescription" in f for f in m.flags) for m in resp.medicines)
    by = {m.name.lower(): m for m in resp.medicines}
    assert by["ibuprofen"].food == "after"
    assert by["diclofenac"].schedule.slots() == ["night"]
    assert by["mefenamic acid"].schedule.when_needed and by["mefenamic acid"].schedule.slots() == []
    assert llm.verify_calls == 0   # every name matched without needing the AI verifier


# ------------------------------------------------- ask for days + calendar

from datetime import datetime
from zoneinfo import ZoneInfo

from pipeline.calendar_ics import build_schedule
from pipeline.schemas import ScheduleRequest

client = TestClient(app)


def test_asks_for_days_when_not_written():
    resp = run_scan(image_bytes(), FakeLLM(items=GENERIC_SAMPLE))      # no "x 5 days" this time
    by = {m.name.lower(): m for m in resp.medicines}
    assert resp.ask_duration
    assert by["paracetamol"].ask_duration
    assert "kitne din" in by["paracetamol"].duration_question.roman_urdu
    assert not by["mefenamic acid"].ask_duration          # SOS only: no reminders, nothing to ask


def test_does_not_ask_when_days_written():
    resp = run_scan(image_bytes(), FakeLLM(items=GENERIC_SAMPLE, shared_dosage="x 5 days"))
    assert not resp.ask_duration
    assert all(m.duration_question is None for m in resp.medicines)


def _req(**kw):
    meds = [
        {"id": 0, "name": "Paracetamol", "dose": "1", "form": "tablet",
         "schedule": {"morning": True, "night": True}, "food": "after", "duration_days": 5},
        {"id": 1, "name": "Mefenamic Acid", "dose": "1", "form": "capsule",
         "schedule": {"when_needed": True}, "duration_days": 0},
    ]
    return ScheduleRequest(**{"medicines": meds, "start_date": "2026-11-08", **kw})


def test_calendar_events_and_end_date():
    now = datetime(2026, 11, 8, 7, 0, tzinfo=ZoneInfo("Asia/Karachi"))
    out = build_schedule(_req(), now=now)
    assert out.events == 2                                   # morning + night; SOS gets no event
    assert out.ics.count("BEGIN:VEVENT") == 2
    assert "RRULE:FREQ=DAILY;COUNT=5" in out.ics
    assert "DTSTART;TZID=Asia/Karachi:20261108T080000" in out.ics
    assert "BEGIN:VALARM" in out.ics
    para = out.medicines[0]
    assert para.end_date == "2026-11-12"
    assert "for 5 days" in para.instructions.en and "5 din tak" in para.instructions.roman_urdu
    assert len(out.calendar_links) == 2 and out.missing_duration == []
    assert all(len(line.encode()) <= 75 for line in out.ics.split("\r\n"))


def test_past_time_today_starts_tomorrow():
    now = datetime(2026, 11, 8, 10, 0, tzinfo=ZoneInfo("Asia/Karachi"))   # 08:00 already passed
    out = build_schedule(_req(), now=now)
    assert "DTSTART;TZID=Asia/Karachi:20261109T080000" in out.ics
    assert "DTSTART;TZID=Asia/Karachi:20261108T213000" in out.ics


def test_missing_days_repeat_daily_and_reported():
    req = _req()
    req.medicines[0].duration_days = 0
    out = build_schedule(req)
    assert out.missing_duration == [0]
    assert "RRULE:FREQ=DAILY\r\n" in out.ics
    assert out.medicines[0].end_date is None


def test_schedule_endpoints():
    body = _req(slot_times={"morning": "09:15"}).model_dump()
    r = client.post("/schedule", json=body)
    assert r.status_code == 200 and r.json()["events"] == 2
    assert "T091500" in r.json()["ics"]
    f = client.post("/schedule.ics", json=body)
    assert f.status_code == 200 and f.headers["content-type"].startswith("text/calendar")
    assert client.post("/schedule", json={**body, "timezone": "Mars/Base"}).status_code == 400
    assert client.post("/schedule", json={**body, "medicines": []}).status_code == 400


# --------------------------------------------- lessons from the 53 sample prescriptions

def test_as_advised_injection_is_not_low_confidence():
    item = RawItem(raw_text="Inj Enoxaparin 40mg as advised", name_guess="Enoxaparin", strength="40mg",
                   form="injection", dosage_as_written="as advised", legibility="high")
    m = run_scan(image_bytes(), FakeLLM(items=[item], shared_dosage="x 5 days")).medicines[0]
    assert m.match.matched and m.confidence == "medium"
    assert m.schedule.slots() == [] and not m.ask_duration
    assert "doctor advised" in m.instructions.en and "jaise doctor ne bataya" in m.instructions.roman_urdu
    assert not any("No timing" in f for f in m.flags)


def test_cream_says_apply():
    item = RawItem(raw_text="Cr Betamethasone 0.1% apply BD", name_guess="Betamethasone", strength="0.1%",
                   form="cream", dosage_as_written="apply BD", legibility="high")
    m = run_scan(image_bytes(), FakeLLM(items=[item])).medicines[0]
    assert m.instructions.en.startswith("Apply on the skin in the morning and at night")
    assert m.instructions.roman_urdu.endswith("lagayein.")


def test_puffs_stay_plural():
    assert parse_dosing("2 puffs BD").quantity == "2 puffs"
    assert parse_dosing("1 puff OD").quantity == "1 puff"


@pytest.mark.parametrize("read_as, expected", [
    ("Nfedipine", "Nifedipine"), ("Temozolamide", "Temozolomide"), ("Lisinoprl", "Lisinopril"),
    ("Amoxicillin-clavulanate", "Amoxicillin-clavulanate"), ("Sodium valproate", "Sodium Valproate"),
    ("Methylcobalamin (Vitamin B12)", "Methylcobalamin"), ("Adrenaline (epinephrine)", "Adrenaline"),
])
def test_sample_names_match(read_as, expected):
    index = get_index()
    cands = index.search(read_as)
    assert cands and cands[0].brand.lower() == expected.lower()


def test_all_samples_offline_oracle():
    """Every labelled sample, assuming Gemini reads each line perfectly: rules + database + translations."""
    import json
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    from run_eval import compare, expected, oracle_llm, _same_name
    samples = json.loads((Path(__file__).resolve().parent.parent / "eval" / "labels.json").read_text(encoding="utf-8"))
    for s in samples:
        meds = run_scan(image_bytes(), oracle_llm(s)).medicines
        for item in s["items"]:
            exp = expected(item, s["shared"])
            got = next(g for g in meds if _same_name(g.name, exp["name"]))
            assert compare(exp, got) == [], (s["file"], item["name"])


# --------------------------------------------------------------- safety checks

def _item(name, dosage, form="tablet"):
    return RawItem(raw_text=f"{name} {dosage}", name_guess=name, form=form, dosage_as_written=dosage, legibility="high")


def test_two_nsaids_flagged():
    meds = run_scan(image_bytes(), FakeLLM(items=GENERIC_SAMPLE, shared_dosage="x 5 days")).medicines
    by = {m.name.lower(): m for m in meds}
    for n in ("ibuprofen", "diclofenac", "naproxen", "mefenamic acid"):
        assert any("same type (NSAID" in f for f in by[n].flags), n
        assert by[n].confidence != "high"
    assert not any("same type" in f for f in by["paracetamol"].flags)


def test_daily_methotrexate_flagged():
    m = run_scan(image_bytes(), FakeLLM(items=[_item("Methotrexate", "1+1+1")])).medicines[0]
    assert any("once a WEEK" in f for f in m.flags) and m.confidence != "high"


def test_same_medicine_twice_and_paracetamol_combo():
    meds = run_scan(image_bytes(), FakeLLM(items=[_item("Panadol", "1+0+1"), _item("Panadol Extra", "SOS"),
                                                  _item("Panadol", "0+0+1")])).medicines
    assert any("more than once" in f for f in meds[0].flags)
    assert any("paracetamol-containing" in f for f in meds[1].flags)


def test_drowsiness_is_info_only():
    m = run_scan(image_bytes(), FakeLLM(items=[_item("Alprazolam", "0+0+1")], shared_dosage="x 5 days")).medicines[0]
    assert any("drowsiness" in f for f in m.flags) and m.confidence == "high"


def test_rescan_of_same_photo_uses_cache(monkeypatch):
    import app as app_module
    calls = FakeLLM()
    monkeypatch.setattr(app_module, "get_llm", lambda: calls)
    app_module._CACHE.clear()
    files = {"file": ("rx.jpg", image_bytes(), "image/jpeg")}
    a = client.post("/scan", files=files).json()
    b = client.post("/scan", files=files).json()
    assert a == b and calls.extract_calls == 1


def test_gemini_retries_rate_limit(monkeypatch):
    import pipeline.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    g = llm_mod.GeminiLLM.__new__(llm_mod.GeminiLLM)
    g.model = "x"
    attempts = []

    class Models:
        def generate_content(self, **kw):
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return "ok"

    g.client = type("C", (), {"models": Models()})()
    assert g._generate(contents="hi") == "ok" and len(attempts) == 3

    attempts.clear()
    Models.generate_content = lambda self, **kw: (_ for _ in ()).throw(ValueError("400 bad request"))
    with pytest.raises(ValueError):
        g._generate(contents="hi")      # real errors are not retried


# ------------------------------------------------------------------ dose tracker

from pipeline.tracker import TrackerRequest, build_tracker


def _tracker(log, now, **kw):
    meds = [
        {"id": 0, "name": "Panadol", "dose": "1", "form": "tablet", "schedule": {"morning": True, "night": True},
         "duration_days": 3, "start_date": "2026-11-08", "created_at": "2026-11-08T07:00:00"},
        {"id": 1, "name": "Brufen", "dose": "1", "form": "tablet", "schedule": {"when_needed": True},
         "duration_days": 0, "start_date": "2026-11-08"},
    ]
    return build_tracker(TrackerRequest(medicines=meds, log=log, now=now, **kw))


def test_tracker_counts_taken_missed_and_upcoming():
    log = [{"medicine_id": 0, "date": "2026-11-08", "slot": "morning"},
           {"medicine_id": 0, "date": "2026-11-09", "slot": "morning"},
           {"medicine_id": 0, "date": "2026-11-09", "slot": "night", "status": "skipped"},
           {"medicine_id": 1, "date": "2026-11-09", "slot": "when_needed"}]
    r = _tracker(log, "2026-11-10T09:00:00")
    p = r.medicines[0]
    # 08 morning taken, 08 night missed, 09 morning taken, 09 night skipped, 10 morning due (within grace)
    assert (p.taken, p.missed, p.skipped, p.expected_so_far) == (2, 1, 1, 4)
    assert p.adherence_percent == 50 and p.doses_left == 2
    assert [d.status for d in r.today] == ["due", "upcoming"]
    assert p.next_dose.slot == "morning" and p.next_dose.date == "2026-11-10"
    assert r.medicines[1].as_needed_taken == 1 and r.medicines[1].expected_so_far == 0
    assert "khuraak ka waqt" in r.summary.roman_urdu
    assert [h.date for h in r.history][-1] == "2026-11-10"


def test_tracker_streak_and_course_end():
    log = [{"medicine_id": 0, "date": d, "slot": s}
           for d in ("2026-11-08", "2026-11-09", "2026-11-10") for s in ("morning", "night")]
    r = _tracker(log, "2026-11-12T10:00:00")
    p = r.medicines[0]
    assert p.adherence_percent == 100 and p.streak_days == 3 and p.doses_left == 0 and p.next_dose is None
    assert "Shabash" in r.summary.roman_urdu


def test_tracker_missed_message_and_endpoint():
    r = _tracker([], "2026-11-08T23:59:00", grace_minutes=60)
    assert r.missed_recent and "reh gayi" in r.summary.roman_urdu
    body = {"medicines": [{"id": 0, "name": "Panadol", "schedule": {"morning": True}, "duration_days": 2,
                           "start_date": "2026-11-08"}], "log": [], "now": "2026-11-08T12:00:00"}
    resp = client.post("/tracker/summary", json=body)
    assert resp.status_code == 200 and resp.json()["medicines"][0]["missed"] == 1


def test_gemma_reply_without_json_mode_is_parsed():
    from pipeline.llm import _parse
    from pipeline.schemas import ExtractResult
    reply = type("R", (), {"parsed": None, "text": '```json\n{"is_prescription": true, "items": []}\n```'})()
    assert _parse(reply, ExtractResult).is_prescription


def test_env_file_loading(tmp_path, monkeypatch):
    from pipeline.env import load_env
    monkeypatch.delenv("RXREAD_TEST_KEY", raising=False)
    monkeypatch.delenv("RXREAD_PLACEHOLDER", raising=False)
    f = tmp_path / ".env"
    f.write_text('# comment\nRXREAD_TEST_KEY="abc123"\nRXREAD_PLACEHOLDER=paste-your-key-here\n', encoding="utf-8")
    load_env(f)
    import os
    assert os.environ["RXREAD_TEST_KEY"] == "abc123" and "RXREAD_PLACEHOLDER" not in os.environ


def test_few_shot_examples_are_valid_and_sent(monkeypatch):
    from pipeline import llm as llm_mod
    from pipeline.schemas import ExtractResult
    examples = llm_mod.load_examples()
    assert len(examples) == 2 and all(ex["bytes"][:2] == b"\xff\xd8" for ex in examples)
    for ex in examples:
        ExtractResult.model_validate_json(ex["answer_json"])

    sent = {}
    g = llm_mod.GeminiLLM.__new__(llm_mod.GeminiLLM)
    g.model, g.few_shot = "gemini-x", True
    g._generate = lambda **kw: sent.update(kw) or type("R", (), {"parsed": ExtractResult(is_prescription=True)})()
    g.extract(image_bytes(), "image/jpeg")
    assert len(sent["contents"]) == 7       # 2 x (photo + answer) + intro + photo + prompt
    monkeypatch.setenv("GEMINI_FEW_SHOT", "1")
    assert llm_mod.few_shot_enabled()


# ------------------------------------------------------------------ Grok provider

def test_provider_choice(monkeypatch):
    from pipeline.llm import provider_name
    for k in ("LLM_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY", "GROK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-test")
    assert provider_name() == "grok"
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test")
    assert provider_name() == "gemini"
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    assert provider_name() == "grok"


def test_grok_request_and_schema_fallback(monkeypatch):
    import json as _json
    from pipeline.llm import GrokLLM
    g = GrokLLM(api_key="xai-test", model="grok-4.7", few_shot=False)
    bodies = []
    answer = {"is_prescription": True, "items": [{"raw_text": "Tab Panadol 1+0+1", "name_guess": "Panadol",
                                                  "dosage_as_written": "1+0+1", "legibility": "high"}]}

    def fake_post(body):
        bodies.append(_json.loads(_json.dumps(body)))
        if "response_format" in body:
            raise RuntimeError('400 {"error": "response_format json_schema not supported for this model"}')
        return {"choices": [{"message": {"content": "```json\n" + _json.dumps(answer) + "\n```"}}]}

    g._post = fake_post
    result = g.extract(image_bytes(), "image/jpeg")
    assert result.items[0].name_guess == "Panadol"
    first = bodies[0]["messages"][0]["content"]
    assert first[0]["type"] == "image_url" and first[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert bodies[0]["model"] == "grok-4.7" and "response_format" in bodies[0]
    assert "response_format" not in bodies[1] and "JSON schema" in bodies[1]["messages"][0]["content"][-1]["text"]
    assert g._schema_mode is False          # remembered for the next calls


def test_full_scan_through_grok(monkeypatch):
    import json as _json
    from pipeline.llm import GrokLLM
    g = GrokLLM(api_key="xai-test", few_shot=False)
    replies = iter([
        {"is_prescription": True, "shared_dosage_as_written": "x 5 days", "items": [
            {"raw_text": "Tab Ibuprofen 400mg 1+0+1 p/c", "name_guess": "Ibuprofen", "strength": "400mg",
             "form": "tablet", "dosage_as_written": "1+0+1 p/c", "legibility": "high"}]},
    ])
    g._post = lambda body: {"choices": [{"message": {"content": _json.dumps(next(replies))}}]}
    m = run_scan(image_bytes(), g).medicines[0]
    assert m.name == "Ibuprofen" and m.food == "after" and m.duration_days == 5


def test_groq_provider(monkeypatch):
    import json as _json
    from pipeline.llm import GroqLLM, make_llm, provider_name
    for k in ("LLM_PROVIDER", "GEMINI_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert provider_name() == "groq"
    g = make_llm(few_shot=False)
    assert isinstance(g, GroqLLM) and g.model == "qwen/qwen3.8-27b"
    sent = []
    answer = {"is_prescription": True, "items": [{"raw_text": "Tab Panadol 1+0+1", "name_guess": "Panadol",
                                                  "dosage_as_written": "1+0+1", "legibility": "high"}]}
    g._post = lambda body: sent.append(body) or {"choices": [{"message": {"content": _json.dumps(answer)}}]}
    assert g.extract(image_bytes(), "image/jpeg").items[0].name_guess == "Panadol"
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert "api.groq.com" in g.base_url and "JSON schema" in sent[0]["messages"][0]["content"][-1]["text"]
