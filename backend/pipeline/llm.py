"""The two AI calls in the pipeline, plus a fake used for tests and the demo.

  1. extract  - vision: read the prescription photo and TRANSCRIBE each medicine line
  2. verify   - text: pick the right medicine from real database candidates (or none)

Both use structured output (a Pydantic schema), temperature 0, and prompts that
tell the model to copy rather than guess. Interpretation of dosing codes happens
in dosing.py, not here.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Protocol

from .schemas import ExtractResult, RawItem, VerifyChoice, VerifyResult

DEFAULT_MODEL = "gemini-3.5-flash"

log = logging.getLogger("rxread.llm")

# Rate limits and brief server hiccups are retried; anything else fails straight away.
_TRANSIENT = ("429", "500", "502", "503", "504", "resource_exhausted", "unavailable", "overloaded",
              "deadline", "timeout", "timed out", "internal")
RETRY_WAITS = [2.0, 6.0]      # seconds; keeps a scan well inside Vercel's 60 s limit

EXTRACT_PROMPT = """You are reading a photo of a medical prescription written by a doctor in Pakistan.
Your job is to TRANSCRIBE each medicine line accurately. You are not a doctor and must not add,
remove or change anything the doctor wrote.

For every medicine on the prescription, return one item:
- raw_text: the whole line exactly as written (keep codes like 1+0+1, BD, TDS, HS, SOS, AC, PC, x5/7, ½).
- name_guess: the medicine name as best you can read it. Drop the strength and any Tab/Cap/Syp/Inj/Inh/Cr/Oint
  prefix. If an alternative name is in brackets, e.g. "Methylcobalamin (Vitamin B12)", use the main name only.
  Combination medicines keep their hyphen, e.g. "Levodopa-carbidopa".
- strength, form: as written. Tab -> tablet, Cap -> capsule, Syp/Syr -> syrup, Inj -> injection,
  Inh -> inhaler, Cr/Oint -> cream. Insulin is an injection.
- dosage_as_written: copy ONLY the dose/frequency/food/duration part exactly as written. On long lines the
  dosage is sometimes written on the NEXT line, under the medicine name: it still belongs to that medicine.
  Copy "as advised" / "apply BD" / "2 puffs BD" as written.
- ai_* fields: your interpretation of that dosage, used only to double-check. Common shorthand:
  "1+0+1" = morning and night; "1+1+1" = morning, afternoon and night; "0+0+1" = night;
  OD = once daily, BD = twice daily, TDS = three times daily, QID = four times daily,
  HS = at bedtime, SOS/PRN = only when needed, AC = before food, PC = after food,
  "x5/7" = for 5 days, "1/52" = 1 week, "1/12" = 1 month.
- legibility: be honest. "low" if you are unsure about the name or the dosage.

- Doctors may write either a brand name (Panadol, Brufen) or a generic name (Paracetamol, Ibuprofen,
  Mefenamic acid). Copy whichever is written; do not convert one into the other.
- "p/c" means PC (after food) and "a/c" means AC (before food).

Shared instructions:
- If a duration or instruction is written on its own line, not attached to one medicine (for example
  "x 5 days" under the list), copy it into shared_dosage_as_written. Do NOT copy it into the items.

Rules:
- Never invent a medicine. If a line is unreadable, still return it with your best raw_text and legibility "low".
- Ignore the patient's name, age, clinic address, diagnosis notes, tests and the doctor's signature.
- Ignore watermarks and labels such as "SAMPLE" or "not for medical use". A page laid out as a prescription
  with medicine lines is still a prescription.
- If the image is not a prescription, set is_prescription to false and return no items."""

EXTRACT_PROMPT_STRICT = EXTRACT_PROMPT + """

This is a SECOND, more careful attempt: the first reading had unclear items.
Look at each letter of every medicine name and each character of the dosage. Do not guess -
mark anything you cannot read clearly as legibility "low"."""

VERIFY_PROMPT = """You check medicine names read from a handwritten prescription in Pakistan.
For each item you get the text exactly as written and a numbered list of real medicines from our database.
Pick the candidate that the handwriting most likely refers to, considering spelling, the strength
and the form written. If NONE of the candidates plausibly match, answer -1. It is much better to
answer -1 than to pick a wrong medicine.

Items:
{items}

Return one choice per item."""


class LLM(Protocol):
    def extract(self, image_bytes: bytes, mime_type: str, strict: bool = False) -> ExtractResult: ...
    def verify(self, items: list[dict]) -> VerifyResult: ...


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai  # imported lazily so tests don't need the SDK configured

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    def _generate(self, **kwargs):
        for wait in [*RETRY_WAITS, None]:
            try:
                return self.client.models.generate_content(model=self.model, **kwargs)
            except Exception as exc:
                text = f"{type(exc).__name__} {exc}".lower()
                if wait is None or not any(t in text for t in _TRANSIENT):
                    raise
                log.warning("Gemini call failed (%s), retrying in %.0fs", type(exc).__name__, wait)
                time.sleep(wait)

    @property
    def _native_json(self) -> bool:
        # Gemma models (e.g. gemma-4-31b-it) may not accept response_schema; for them the
        # schema goes into the prompt and the JSON is pulled out of the text reply.
        return not self.model.lower().startswith("gemma")

    def _config(self, schema):
        from google.genai import types

        if not self._native_json:
            return types.GenerateContentConfig(temperature=0)
        return types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=schema,
        )

    def _prompt(self, prompt: str, schema) -> str:
        if self._native_json:
            return prompt
        return (prompt + "\n\nReply with ONLY a JSON object (no markdown, no explanation) that matches this "
                "JSON schema:\n" + json.dumps(schema.model_json_schema()))

    def extract(self, image_bytes: bytes, mime_type: str, strict: bool = False) -> ExtractResult:
        from google.genai import types

        prompt = self._prompt(EXTRACT_PROMPT_STRICT if strict else EXTRACT_PROMPT, ExtractResult)
        response = self._generate(
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt],
            config=self._config(ExtractResult),
        )
        return _parse(response, ExtractResult)

    def verify(self, items: list[dict]) -> VerifyResult:
        if not items:
            return VerifyResult()
        response = self._generate(
            contents=self._prompt(VERIFY_PROMPT.format(items=json.dumps(items, indent=2, ensure_ascii=False)),
                                  VerifyResult),
            config=self._config(VerifyResult),
        )
        return _parse(response, VerifyResult)


def _parse(response, model_cls):
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, model_cls):
        return parsed
    text = (response.text or "").strip()
    if text.startswith("```"):                       # ```json ... ``` from models without JSON mode
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]
    return model_cls.model_validate_json(text)


# ------------------------------------------------------------------ fake

class FakeLLM:
    """Deterministic stand-in for Gemini. Used by tests, /demo, and frontend
    development before the API key is set up."""

    def __init__(self, items: list[RawItem] | None = None, strict_items: list[RawItem] | None = None,
                 verify_choice: int = 0, is_prescription: bool = True, shared_dosage: str = ""):
        self.items = items if items is not None else SAMPLE_ITEMS
        self.shared_dosage = shared_dosage
        self.strict_items = strict_items
        self.verify_choice = verify_choice
        self.is_prescription = is_prescription
        self.extract_calls = 0
        self.verify_calls = 0

    def extract(self, image_bytes: bytes, mime_type: str, strict: bool = False) -> ExtractResult:
        self.extract_calls += 1
        items = self.strict_items if (strict and self.strict_items is not None) else self.items
        return ExtractResult(is_prescription=self.is_prescription, items=[i.model_copy() for i in items],
                             shared_dosage_as_written=self.shared_dosage)

    def verify(self, items: list[dict]) -> VerifyResult:
        self.verify_calls += 1
        return VerifyResult(choices=[VerifyChoice(item_index=i["item_index"], choice=self.verify_choice) for i in items])


SAMPLE_ITEMS = [
    RawItem(raw_text="Tab Panadol 500mg 1+0+1 PC x 5/7", name_guess="Panadol", strength="500mg", form="tablet",
            dosage_as_written="1+0+1 PC x 5/7", ai_dose_quantity="1", ai_morning=True, ai_night=True,
            ai_food="after", ai_duration_days=5, legibility="high"),
    RawItem(raw_text="Tab Augmtn 625 BD x 7 days", name_guess="Augmtn", strength="625", form="tablet",
            dosage_as_written="BD x 7 days", ai_dose_quantity="1", ai_morning=True, ai_night=True,
            ai_food="unknown", ai_duration_days=7, legibility="medium"),
    RawItem(raw_text="Cap Risek 20mg OD AC x 2/52", name_guess="Risek", strength="20mg", form="capsule",
            dosage_as_written="OD AC x 2/52", ai_dose_quantity="1", ai_morning=True,
            ai_food="before", ai_duration_days=14, legibility="high"),
    RawItem(raw_text="Syp Hydryllin 2 tsp TDS", name_guess="Hydryllin", form="syrup",
            dosage_as_written="2 tsp TDS", ai_dose_quantity="2 tsp", ai_morning=True, ai_afternoon=True,
            ai_night=True, legibility="high"),
]
