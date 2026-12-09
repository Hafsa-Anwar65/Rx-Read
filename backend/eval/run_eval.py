"""Measure how accurately RxRead reads the sample prescriptions.

eval/labels.json holds the correct answer for every sample photo (read by hand).
This script runs each photo through the real pipeline and compares.

  # real test: Gemini reads the photos (needs GEMINI_API_KEY)
  python eval/run_eval.py                 # uses the photos in eval/samples and eval/real
  python eval/run_eval.py --only real     # only the real prescriptions

  # offline check of everything AFTER the AI (rules, database, translations):
  # pretends Gemini read every line perfectly. No API key needed.
  python eval/run_eval.py --oracle

  Options: --model gemini-3.5-flash   --only filled2   --report eval/report.json

A medicine counts as correct when the name, the times of day, "when needed",
food timing and number of days all match. Run it after every prompt or
database change to see if accuracy went up or down.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pipeline.env import describe_key, load_env  # noqa: E402

load_env()

from pipeline.graph import run_scan            # noqa: E402
from pipeline.llm import FakeLLM, make_llm, provider_name  # noqa: E402
from pipeline.retriever import normalise       # noqa: E402
from pipeline.schemas import RawAdvice, RawItem  # noqa: E402

SLOT_NAMES = ("morning", "afternoon", "night")


# ------------------------------------------------ expected answer (independent of dosing.py)

def expected(item: dict, shared: str) -> dict:
    d = item["dosage"].lower()
    slots, when_needed = [], False
    m = re.search(r"(\d)\s*\+\s*(\d)\s*\+\s*(\d)", d)
    if m:
        slots = [s for s, v in zip(SLOT_NAMES, m.groups()) if v != "0"]
    elif re.search(r"(\d)\s*[x×]\s*([1-4])\b", d):
        times = int(re.search(r"(\d)\s*[x×]\s*([1-4])\b", d).group(2))
        slots = [["morning"], ["morning", "night"], ["morning", "afternoon", "night"],
                 ["morning", "afternoon", "evening", "night"]][times - 1]
    elif "bd" in d.split():
        slots = ["morning", "night"]
    elif "tds" in d.split():
        slots = ["morning", "afternoon", "night"]
    if "sos" in d.split():
        when_needed = True
    food = "after" if re.search(r"\bp\s*/\s*c\b|\bpc\b", d) else "before" if re.search(r"\ba\s*/\s*c\b|\bac\b", d) else None
    days_m = re.search(r"(\d+)\s*days?", shared or "")
    days = int(days_m.group(1)) if days_m and (slots or when_needed) else None
    return {"name": item["name"], "slots": slots, "when_needed": when_needed, "food": food, "days": days,
            "names": [item["name"], *item.get("also_ok", [])], "block": item.get("block", 0)}


def _same_name(a: str, b: str) -> bool:
    na, nb = normalise(a).replace("-", " "), normalise(b).replace("-", " ")
    return na == nb or na.split(" (")[0] == nb


def compare(exp: dict, got) -> list[str]:
    """Returns the list of mistakes (empty = correct)."""
    errors = []
    if not got.match.matched or not any(_same_name(got.name, n) for n in exp.get("names", [exp["name"]])):
        errors.append(f'name: got "{got.name}"{"" if got.match.matched else " (not recognised)"}')
    if got.schedule.slots() != exp["slots"]:
        errors.append(f"times: got {got.schedule.slots()} expected {exp['slots']}")
    if got.schedule.when_needed != exp["when_needed"]:
        errors.append("when-needed mismatch")
    if exp["food"] and got.food != exp["food"]:
        errors.append(f"food: got {got.food} expected {exp['food']}")
    if exp["days"] is not None and got.duration_days != exp["days"]:
        errors.append(f"days: got {got.duration_days} expected {exp['days']}")
    if got.block != exp.get("block", 0):
        errors.append(f"block: got {got.block + 1} expected {exp.get('block', 0) + 1} (mixed up two prescriptions)")
    return errors


# ------------------------------------------------ oracle: perfect transcription

def oracle_llm(sample: dict) -> FakeLLM:
    items = [
        RawItem(raw_text=f"{i['name']} {i['strength']} {i['dosage']}", name_guess=i["name"], strength=i["strength"],
                form=i["form"], dosage_as_written=i["dosage"], legibility="high", block=i.get("block", 0))
        for i in sample["items"]
    ]
    advice = [RawAdvice(text=a["text"], kind=a.get("kind", "advice"), block=a.get("block", 0))
              for a in sample.get("advice", [])]
    return FakeLLM(items=items, shared_dosage=sample["shared"], advice=advice, blocks=sample.get("blocks", 1))


def blank_image() -> bytes:
    import cv2
    import numpy as np
    return cv2.imencode(".jpg", np.full((600, 450, 3), 255, np.uint8))[1].tobytes()


def _hint(error: str) -> str:
    e = error.lower()
    if "api key" in e or "api_key" in e or "401" in e or "403" in e or "permission" in e:
        return ("  -> The API key is wrong, or (xAI) the account has no credits. Check the 'API key:' line at the top.\n"
                "     If it says 'from this terminal's environment variable', an old value is overriding backend/.env:\n"
                "     run  Remove-Item Env:GEMINI_API_KEY ; Remove-Item Env:XAI_API_KEY  (or open a new terminal).\n"
                "     Otherwise copy the key again (Gemini: aistudio.google.com/apikey, Grok: console.x.ai) into backend/.env.")
    if "404" in e or "not found" in e or "not supported" in e:
        return ("  -> This model name isn't available for your key. Gemini: --model gemini-3.6-flash ; "
                "Groq: --model qwen/qwen3.8-27b ; Grok: --model grok-4.6  (or set GEMINI_MODEL / GROK_MODEL in .env).")
    if "429" in e or "resource_exhausted" in e or "quota" in e:
        return "  -> Rate limit / quota. Wait a minute, or use --delay 15."
    if "connect" in e or "network" in e or "ssl" in e:
        return "  -> No connection to Google. Check the internet / VPN."
    return "  -> Run: pip install -U google-genai   then try again."


# ------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser()
    # eval/ holds samples/ (20 synthetic) and real/ (real prescriptions, personal details blacked out)
    default_images = HERE if (HERE / "samples").exists() else HERE.parent.parent.parent / "Samples (Training)"
    ap.add_argument("--images", default=str(default_images),
                    help="folder with the sample photos (sub-folders as in labels.json)")
    ap.add_argument("--labels", default=str(HERE / "labels.json"))
    ap.add_argument("--oracle", action="store_true", help="skip Gemini: assume every line was read perfectly")
    ap.add_argument("--model", default=None, help="Gemini model, e.g. gemini-3.5-flash")
    ap.add_argument("--only", default="", help="only files whose path contains this text")
    ap.add_argument("--report", default=str(HERE / "report.json"))
    ap.add_argument("--provider", choices=["gemini", "grok", "groq"], default=None,
                    help="which AI to use (default: LLM_PROVIDER in .env, or whichever key is set)")
    ap.add_argument("--few-shot", action="store_true",
                    help="show Gemini 2 worked example prescriptions first (compare with and without)")
    ap.add_argument("--delay", type=float, default=4.0,
                    help="seconds to wait between photos (free Gemini keys allow only a few requests a minute)")
    args = ap.parse_args()

    samples = [s for s in json.loads(Path(args.labels).read_text(encoding="utf-8")) if args.only in s["file"]]
    found: dict[str, Path] = {}
    if not args.oracle and Path(args.images).exists():
        # match photos to answers by their content, so file names and folders don't matter
        import hashlib
        by_hash = {}
        for f in Path(args.images).rglob("*"):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                by_hash.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), f)
        for s_ in samples:
            if s_.get("sha256") in by_hash:
                found[s_["file"]] = by_hash[s_["sha256"]]
        samples = [s_ for s_ in samples if s_["file"] in found]
        print(f"{len(found)} photos in {args.images} have a known answer")
    from pipeline.llm import few_shot_enabled, load_examples
    if not args.oracle and (args.few_shot or few_shot_enabled()):
        # the example photos would be answered from memory, so leave them out of the score
        used = {e["source"] for e in load_examples()}
        samples = [s for s in samples if s["file"] not in used]
    if args.oracle:
        llm = None
    else:
        prov = args.provider or provider_name()
        key_name = {"grok": "XAI_API_KEY", "xai": "XAI_API_KEY", "groq": "GROQ_API_KEY"}.get(prov, "GEMINI_API_KEY")
        if key_name == "XAI_API_KEY" and os.environ.get("XAI_API_KEY", "").startswith("gsk_"):
            print("Note: that's a GroqCloud key (gsk_), so using Groq instead of xAI Grok.")
        print(f"API key: {describe_key(key_name)}")
        try:
            llm = make_llm(model=args.model, few_shot=args.few_shot or None, provider=args.provider)
        except RuntimeError as exc:
            print(f"ERROR: {exc}.\n  Windows (cmd):        set GEMINI_API_KEY=your-key\n"
                  "  Windows (PowerShell): $env:GEMINI_API_KEY=\"your-key\"\n"
                  "  Or test without AI:   python eval/run_eval.py --oracle")
            return 1
        except ImportError:
            print("ERROR: google-genai is not installed. Run: pip install -r requirements.txt")
            return 1
        if not Path(args.images).exists():
            print(f"ERROR: photo folder not found: {args.images}\n"
                  '  Pass it with --images "path\\to\\Samples (Training)"')
            return 1
    mode = "oracle (no AI)" if args.oracle else f"{type(llm).__name__.replace('LLM', '')} {llm.model}" + (" + few-shot examples" if llm.few_shot else "")
    print(f"{len(samples)} prescriptions, mode = {mode}\n")

    total = correct = needs_review_ok = 0
    report = []
    t0 = time.time()
    errors_in_a_row: list[str] = []
    false_meds = advice_total = advice_found = 0
    for n, s in enumerate(samples):
        if n and not args.oracle and args.delay:
            time.sleep(args.delay)
        if args.oracle:
            resp = run_scan(blank_image(), oracle_llm(s))
        else:
            path = found.get(s["file"], Path(args.images) / s["file"])
            if not path.exists():
                print(f"  ! missing {path}")
                continue
            try:
                resp = run_scan(path.read_bytes(), llm)
            except KeyboardInterrupt:
                print("\nStopped. Partial results are in the report.")
                break
            except Exception as exc:   # keep going, count as all wrong
                error = f"{type(exc).__name__}: {str(exc)[:500]}"
                print(f"  ! {s['file']}: {error}")
                resp = None
                errors_in_a_row.append(error)
                if len(errors_in_a_row) >= 2 and len(set(errors_in_a_row[-2:])) == 1:
                    print("\nSTOPPED: the same error twice in a row, so it's a setup problem, not accuracy:\n  "
                          + error + "\n" + _hint(error))
                    report.append({"file": s["file"], "error": error, "items": []})
                    Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
                    return 1
            else:
                errors_in_a_row.clear()

        got_meds = list(resp.medicines) if resp and resp.ok else []
        rows = []
        for idx, item in enumerate(s["items"]):
            exp = expected(item, s["shared"])
            # pair by name first, then by position
            got = next((g for g in got_meds if any(_same_name(g.name, n) for n in exp["names"])), None)
            if got is None and idx < len(got_meds):
                got = got_meds[idx]
            errors = ["missing: medicine not returned"] if got is None else compare(exp, got)
            ok = not errors
            total += 1
            correct += ok
            # an error is "caught" if the app at least asked the patient to check that item
            caught = ok or (got is not None and got.confidence != "high")
            needs_review_ok += caught
            rows.append({"expected": exp["name"], "got": got.name if got else None, "ok": ok,
                         "flagged_for_review": bool(got and got.confidence != "high"), "errors": errors})
        extra = len(got_meds) - len(s["items"])
        if extra > 0:
            false_meds += extra          # e.g. a vital sign or a test read as a medicine
        exp_adv = s.get("advice", [])
        got_adv = " | ".join(a.text.lower() for a in (resp.advice if resp else []))
        adv_found = sum(1 for a in exp_adv if all(w in got_adv for w in a["text"].lower().split()))
        advice_total += len(exp_adv)
        advice_found += adv_found
        n_ok = sum(r["ok"] for r in rows)
        mark = "OK " if n_ok == len(rows) and extra <= 0 else "ERR"
        shown = found[s["file"]].name if s["file"] in found else s["file"]
        print(f"{mark} {shown:<22} {n_ok}/{len(rows)}" + (f"  (+{extra} extra)" if extra > 0 else ""))
        for r in rows:
            if not r["ok"]:
                print(f"      {r['expected']:<34} {'; '.join(r['errors'])}"
                      f"{'' if r['flagged_for_review'] else '   <-- NOT flagged'}")
        report.append({"file": s["file"], "attempts": resp.attempts if resp else 0,
                       "error": errors_in_a_row[-1] if (resp is None and errors_in_a_row) else None, "items": rows})
        Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    secs = time.time() - t0
    print(f"\nMedicines fully correct : {correct}/{total} = {100 * correct / max(total, 1):.1f}%")
    print(f"Correct or flagged      : {needs_review_ok}/{total} = {100 * needs_review_ok / max(total, 1):.1f}%"
          "   (wrong items the app asked the patient to check)")
    print(f"Wrong extra 'medicines' : {false_meds}   (things that are not medicines, e.g. vitals or tests)")
    if advice_total:
        print(f"Tests / referrals found : {advice_found}/{advice_total}")
    print(f"Time                    : {secs:.0f}s ({secs / max(len(samples), 1):.1f}s per prescription)")
    Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Details saved to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
