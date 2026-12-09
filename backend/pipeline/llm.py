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
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from .schemas import ExtractResult, RawItem, VerifyChoice, VerifyResult

DEFAULT_MODEL = "gemini-3.5-flash"

log = logging.getLogger("rxread.llm")

# Rate limits and brief server hiccups are retried; anything else fails straight away.
_TRANSIENT = ("429", "500", "502", "503", "504", "resource_exhausted", "unavailable", "overloaded",
              "deadline", "timeout", "timed out", "internal")
RETRY_WAITS = [2.0, 6.0, 10.0]   # seconds; the server's own "try again in Xs" is used when longer
MAX_RETRY_WAIT = 20.0            # keeps a scan inside Vercel's 60 s limit


def _retry_after(text: str) -> float:
    """'Please try again in 2.58s' / 'in 1m3s' -> seconds (capped)."""
    import re as _re
    m = _re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    if not m:
        return 0.0
    return min(MAX_RETRY_WAIT, float(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5)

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

Real doctors' prescriptions in Pakistan (read carefully):
- Most doctors write BRAND names in quick cursive (Panadol, Augmentin, Risek, Nexum, Gravinate, Flagyl,
  Ponstan, Motilium, Brufen, Arinac, Getryl, Glucophage, Concor, Lipiget...). Read the letters you see;
  never replace a brand with a different medicine you think is more likely.
- Lines are often numbered (1, 2, 3 or i, ii, iii) and may start with the Rx symbol. Medicines can be in
  two columns, slanted, or continue on the next line.
- Dosing may be in English codes (1+0+1, 1-0-1, BD, TDS, OD, HS, SOS, AC/PC, x5/7, x1/52), in Roman Urdu
  ("subah shaam", "raat ko", "khane ke baad", "khali pait", "aadhi goli") or in Urdu script
  ("صبح شام", "کھانے کے بعد", "رات کو سوتے وقت"). Copy Urdu exactly in Urdu script; do not translate.
- A changing dose ("1+1+1 x3d then 1+0+1") belongs to ONE medicine: copy the whole thing.
- Crossed-out / struck-through lines were cancelled by the doctor: do NOT return them.
- NOT medicines, never put them in "items": lab tests and investigations (CBC, LFT, RFT, X-ray, USG, ECG,
  HbA1c), diagnosis and history notes (c/o, Dx, h/o, BP 120/80, wt, temp), advice (Adv:, diet, rest, f/u),
  and the doctor's stamp or signature. Tests, referrals and advice go in "advice" instead (see below).
- IV fluids and drips (N/S, D/S, Ringer lactate, "Drip ...") and injections ARE medicines: return them.
- Stamps, letterhead logos and printed pharmacy text are not medicine lines.
- "1x4", "1 x 3", "2x2" mean AMOUNT x TIMES PER DAY (1x4 = one dose four times a day). Copy them exactly.
- Form abbreviations: E/D = eye drops, E/O = eye ointment, N/D = nasal drops, Ear/D = ear drops (form "drops");
  Oint / Cr / Gel = cream; Syp / Susp = syrup; Inj = injection; Inh = inhaler.

Hospital and clinic slips (printed forms):
- Printed boxes such as Patient's Name, Date, Refer to OPD/Ward, Symptoms & Signs, BP, PR (pulse), Saturation,
  Temperature, Weight, Height are FORM FIELDS. The numbers in them (72, 96%, 98F, 30, 129) are vitals,
  never doses. Never return vitals, names or dates as medicines.
- Medicines are usually under "Rx", "Treatment", "Finding & Treatment" or "Tx", often after a dash.
- Doctors write in different ink colours, at an angle, across printed lines, and partly under stamps.
  Read every handwritten line in every direction. A stamp or signature on top does not cancel a line.
- A page can hold SEVERAL separate prescriptions (e.g. two blocks, each with its own Patient's Name and Date).
  Set "blocks" to how many there are and put each line's block number in "block" (0 = top or first block).
  Never mix lines from different blocks.

Tests, referrals and advice (NOT medicines, but return them in "advice"):
- Tests / scans / X-rays: OPG, OCT, RNFL, CBC, LFT, RFT, HbA1c, ECG, USG, X-ray, urine D/R ... -> kind "test".
- "Refer to ...", "review by Dr ...", "orthodontic / eye / ENT clinic" -> kind "referral".
- Other written instructions (diet, rest, follow up in 1 week, "Adv: ...") -> kind "advice".
- Copy each as written, with its block number. If the page has ONLY tests or advice and no medicine,
  it is still a prescription: is_prescription = true, items = [], and fill "advice".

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

SECOND_LOOK_PROMPT = """You are double-checking a reading of the handwritten prescription in this photo (Pakistan).
A first pass already transcribed it. For EVERY item below, look at that line in the photo again:

1. If the item has "candidates": pick the candidate the handwriting refers to, using the letters you can
   actually see, the strength and the form. Doctors write brand names (Panadol, Augmentin, Risek) or generic
   names. If NONE plausibly match, answer -1. A wrong medicine is far worse than -1.
   Items marked "matched_to" are already identified: just put choice 0.
2. dosage_reread: copy ONLY the dosing part of that line (e.g. "1+0+1", "0+0+1 p/c", "BD x 5/7",
   "subah shaam khane ke baad") exactly as you see it now, character by character. Look closely at
   0 versus 1 in codes like 1+0+1. Do not copy the first reading if the photo shows something else.
   If you cannot find the line, leave it empty.

Items (first reading):
{items}

Return one entry per item."""

VERIFY_PROMPT = """You check medicine names read from a handwritten prescription in Pakistan.
For each item you get the text exactly as written and a numbered list of real medicines from our database.
Pick the candidate that the handwriting most likely refers to, considering spelling, the strength
and the form written. If NONE of the candidates plausibly match, answer -1. It is much better to
answer -1 than to pick a wrong medicine.

Items:
{items}

Return one choice per item."""


# ------------------------------------------------------------------ few-shot examples

FEW_SHOT_DIR = Path(__file__).resolve().parent / "fewshot"


def few_shot_enabled() -> bool:
    """GEMINI_FEW_SHOT=1 adds two worked example prescriptions to every scan.
    Costs ~2 extra images per scan; turn it on only if eval/run_eval.py shows it helps."""
    return os.environ.get("GEMINI_FEW_SHOT", "").strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=1)
def load_examples() -> list[dict]:
    meta = json.loads((FEW_SHOT_DIR / "examples.json").read_text(encoding="utf-8"))
    return [{"source": m["source"], "bytes": (FEW_SHOT_DIR / m["image"]).read_bytes(),
             "answer_json": json.dumps(m["answer"], ensure_ascii=False)} for m in meta]


def second_look_enabled() -> bool:
    """SECOND_LOOK=0 turns off the image-based double check (faster, one AI call fewer per scan)."""
    return os.environ.get("SECOND_LOOK", "1").strip().lower() not in ("0", "false", "no", "off")


def _verify_text(items: list[dict], with_image: bool) -> str:
    payload = json.dumps(items, indent=2, ensure_ascii=False)
    return (SECOND_LOOK_PROMPT if with_image else VERIFY_PROMPT).format(items=payload)


class LLM(Protocol):
    def extract(self, image_bytes: bytes, mime_type: str, strict: bool = False) -> ExtractResult: ...
    def verify(self, items: list[dict], image_bytes: bytes | None = None,
               mime_type: str = "image/jpeg") -> VerifyResult: ...


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None, few_shot: bool | None = None):
        from google import genai  # imported lazily so tests don't need the SDK configured

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.few_shot = few_shot_enabled() if few_shot is None else few_shot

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
        contents = []
        if self.few_shot:   # show worked examples first: photo -> the exact answer we expect
            for ex in load_examples():
                contents += [types.Part.from_bytes(data=ex["bytes"], mime_type="image/jpeg"),
                             "EXAMPLE prescription. The correct answer for it is:\n" + ex["answer_json"]]
            contents.append("Now read THIS prescription the same way:")
        response = self._generate(
            contents=[*contents, types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt],
            config=self._config(ExtractResult),
        )
        return _parse(response, ExtractResult)

    def verify(self, items: list[dict], image_bytes: bytes | None = None,
               mime_type: str = "image/jpeg") -> VerifyResult:
        if not items:
            return VerifyResult()
        from google.genai import types

        text = self._prompt(_verify_text(items, image_bytes is not None), VerifyResult)
        contents = [types.Part.from_bytes(data=image_bytes, mime_type=mime_type), text] if image_bytes else text
        response = self._generate(contents=contents, config=self._config(VerifyResult))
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


# ------------------------------------------------------------------ Grok (xAI)

XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_GROK_MODEL = "grok-4.7"


class _Reply:
    """Gives a text reply the same shape as a Gemini response, so _parse works for both."""

    def __init__(self, text: str):
        self.text = text
        self.parsed = None


class GrokLLM:
    """Same two calls as GeminiLLM, through xAI's OpenAI-compatible chat API (no extra packages)."""

    base_url = XAI_BASE_URL
    key_envs = ("XAI_API_KEY", "GROK_API_KEY")
    model_env, default_model = "GROK_MODEL", DEFAULT_GROK_MODEL
    json_mode = "json_schema"        # json_schema | json_object

    def __init__(self, api_key: str | None = None, model: str | None = None, few_shot: bool | None = None):
        self.key = api_key or next((os.environ[k] for k in self.key_envs if os.environ.get(k)), None)
        if not self.key:
            raise RuntimeError(f"{self.key_envs[0]} is not set")
        self.model = model or os.environ.get(self.model_env, self.default_model)
        self.few_shot = few_shot_enabled() if few_shot is None else few_shot
        self._schema_mode = True     # switched off if the model rejects response_format json_schema

    # -- http
    def _post(self, body: dict) -> dict:
        try:
            from openai import OpenAI  # preferred: Cloudflare in front of Groq blocks plain urllib (403 / 1010)
        except ImportError:
            return self._post_urllib(body)
        import openai

        if not hasattr(self, "_client"):
            self._client = OpenAI(api_key=self.key, base_url=self.base_url, timeout=50, max_retries=0)
        try:
            return self._client.chat.completions.create(**body).model_dump()
        except openai.APIStatusError as exc:
            raise RuntimeError(f"{exc.status_code} {str(exc)[:500]}") from exc
        except openai.APIConnectionError as exc:
            raise RuntimeError(f"connection timeout {exc}") from exc

    def _post_urllib(self, body: dict) -> dict:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
            # A browser-like User-Agent: Cloudflare in front of some APIs (Groq) blocks Python's default
            # "Python-urllib" agent with "403 error code: 1010".
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "Accept": "application/json", "User-Agent": "RxRead/1.0 (Mozilla/5.0 compatible)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=50) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"{exc.code} {detail}") from exc

    def _chat(self, content: list[dict], schema) -> _Reply:
        body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": content}]}
        if self.json_mode == "json_object":
            # JSON mode: valid JSON guaranteed, the shape comes from the schema in the prompt
            body["response_format"] = {"type": "json_object"}
            body["messages"][0]["content"] = content + [{"type": "text", "text": _schema_note(schema)}]
        elif self._schema_mode:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "schema": schema.model_json_schema(), "strict": False}}
        for wait in [*RETRY_WAITS, None]:
            try:
                data = self._post(body)
                return _Reply(data["choices"][0]["message"]["content"] or "")
            except RuntimeError as exc:
                text = str(exc).lower()
                if self._schema_mode and text.startswith("400") and ("response_format" in text or "schema" in text):
                    # model doesn't accept the schema: ask for JSON in the prompt instead
                    self._schema_mode = False
                    body.pop("response_format", None)
                    body["messages"][0]["content"] = content + [{"type": "text", "text": _schema_note(schema)}]
                    continue
                if wait is None or not any(t in text for t in _TRANSIENT):
                    raise
                wait = max(wait, _retry_after(text))
                log.warning("%s call failed (%s), retrying in %.0fs", type(self).__name__[:-3], str(exc)[:60], wait)
                time.sleep(wait)
        raise RuntimeError("Grok call failed")

    @staticmethod
    def _image(data: bytes, mime_type: str) -> dict:
        import base64
        url = f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
        return {"type": "image_url", "image_url": {"url": url, "detail": "high"}}

    def extract(self, image_bytes: bytes, mime_type: str, strict: bool = False) -> ExtractResult:
        content: list[dict] = []
        if self.few_shot:
            for ex in load_examples():
                content += [self._image(ex["bytes"], "image/jpeg"),
                            {"type": "text", "text": "EXAMPLE prescription. The correct answer for it is:\n"
                                                     + ex["answer_json"]}]
            content.append({"type": "text", "text": "Now read THIS prescription the same way:"})
        content += [self._image(image_bytes, mime_type),
                    {"type": "text", "text": EXTRACT_PROMPT_STRICT if strict else EXTRACT_PROMPT}]
        return _parse(self._chat(content, ExtractResult), ExtractResult)

    def verify(self, items: list[dict], image_bytes: bytes | None = None,
               mime_type: str = "image/jpeg") -> VerifyResult:
        if not items:
            return VerifyResult()
        content = [self._image(image_bytes, mime_type)] if image_bytes else []
        content.append({"type": "text", "text": _verify_text(items, image_bytes is not None)})
        return _parse(self._chat(content, VerifyResult), VerifyResult)


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


class GroqLLM(GrokLLM):
    """GroqCloud (console.groq.com, keys start with gsk_). Vision model: qwen/qwen3.8-27b, max 3 images/request."""

    base_url = GROQ_BASE_URL
    key_envs = ("GROQ_API_KEY",)
    model_env, default_model = "GROQ_MODEL", DEFAULT_GROQ_MODEL
    json_mode = "json_object"


def _schema_note(schema) -> str:
    return ("Reply with ONLY a JSON object (no markdown, no explanation) that matches this JSON schema:\n"
            + json.dumps(schema.model_json_schema()))


# ------------------------------------------------------------------ choosing the provider

def provider_name() -> str:
    """LLM_PROVIDER=gemini|grok. If unset: grok when only an xAI key exists, otherwise gemini."""
    p = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if p in ("grok", "xai"):
        return "grok"
    if p in ("groq", "groqcloud"):
        return "groq"
    if p == "gemini":
        return "gemini"
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    has_xai = bool(os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY"))
    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    return "grok" if has_xai and not has_gemini else "gemini"


class FallbackLLM:
    """Primary AI with a backup: if the primary fails (down, out of quota, broken answer after its own
    retries), the same call goes to the backup. After a failure the primary is skipped for a minute,
    so the next scans don't wait for it again."""

    COOLDOWN = 60.0

    def __init__(self, primary, backup):
        self.primary, self.backup = primary, backup
        self.model = f"{primary.model} (backup: {type(backup).__name__.replace('LLM', '')} {backup.model})"
        self.few_shot = primary.few_shot
        self._primary_down_until = 0.0

    def _call(self, method: str, *args, **kwargs):
        if time.monotonic() >= self._primary_down_until:
            try:
                return getattr(self.primary, method)(*args, **kwargs)
            except Exception as exc:
                log.warning("primary AI failed (%s: %s), using backup", type(exc).__name__, str(exc)[:80])
                self._primary_down_until = time.monotonic() + self.COOLDOWN
        return getattr(self.backup, method)(*args, **kwargs)

    def extract(self, *args, **kwargs):
        return self._call("extract", *args, **kwargs)

    def verify(self, *args, **kwargs):
        return self._call("verify", *args, **kwargs)


_KEYS = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "grok": ("XAI_API_KEY", "GROK_API_KEY"),
         "groq": ("GROQ_API_KEY",)}


def _single_llm(name: str, model: str | None, few_shot: bool | None):
    if name in ("groq", "groqcloud"):
        return GroqLLM(model=model, few_shot=few_shot)
    if name in ("grok", "xai"):
        key = os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY") or ""
        if key.startswith("gsk_"):   # a GroqCloud key under the xAI name: use Groq (easy mix-up: Grok vs Groq)
            return GroqLLM(api_key=key, model=model if model and not model.startswith("grok") else None,
                           few_shot=few_shot)
        return GrokLLM(model=model, few_shot=few_shot)
    return GeminiLLM(model=model, few_shot=few_shot)


def make_llm(model: str | None = None, few_shot: bool | None = None, provider: str | None = None):
    """The configured AI, plus a backup when LLM_FALLBACK names another provider whose key is set
    (e.g. LLM_PROVIDER=groq, LLM_FALLBACK=gemini). LLM_FALLBACK=none turns the backup off."""
    name = (provider or provider_name()).lower()
    primary = _single_llm(name, model, few_shot)
    backup_name = os.environ.get("LLM_FALLBACK", "").strip().lower()
    if provider or not backup_name or backup_name in ("none", "off", "0", name):
        return primary
    if not any(os.environ.get(k) for k in _KEYS.get(backup_name, ())):
        log.warning("LLM_FALLBACK=%s but its API key is not set: no backup", backup_name)
        return primary
    try:
        return FallbackLLM(primary, _single_llm(backup_name, None, few_shot))
    except Exception as exc:
        log.warning("backup AI could not start (%s): no backup", exc)
        return primary


def ai_configured() -> bool:
    keys = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "grok": ("XAI_API_KEY", "GROK_API_KEY"),
            "groq": ("GROQ_API_KEY",)}[provider_name()]
    return any(os.environ.get(k) for k in keys)


# ------------------------------------------------------------------ fake

class FakeLLM:
    """Deterministic stand-in for Gemini. Used by tests, /demo, and frontend
    development before the API key is set up."""

    def __init__(self, items: list[RawItem] | None = None, strict_items: list[RawItem] | None = None,
                 verify_choice: int = 0, is_prescription: bool = True, shared_dosage: str = "",
                 reread: dict[int, str] | None = None, advice: list | None = None, blocks: int = 1):
        self.items = items if items is not None else SAMPLE_ITEMS
        self.advice = advice or []
        self.blocks = blocks
        self.shared_dosage = shared_dosage
        self.strict_items = strict_items
        self.verify_choice = verify_choice
        self.is_prescription = is_prescription
        self.extract_calls = 0
        self.verify_calls = 0
        self.reread = reread or {}          # item index -> dosage text the "second look" sees
        self.verify_items: list[dict] = []
        self.verify_saw_image = False

    def extract(self, image_bytes: bytes, mime_type: str, strict: bool = False) -> ExtractResult:
        self.extract_calls += 1
        items = self.strict_items if (strict and self.strict_items is not None) else self.items
        return ExtractResult(is_prescription=self.is_prescription, items=[i.model_copy() for i in items],
                             shared_dosage_as_written=self.shared_dosage, blocks=self.blocks,
                             advice=[a.model_copy() for a in self.advice])

    def verify(self, items: list[dict], image_bytes: bytes | None = None,
               mime_type: str = "image/jpeg") -> VerifyResult:
        self.verify_calls += 1
        self.verify_items = items
        self.verify_saw_image = image_bytes is not None
        return VerifyResult(choices=[
            VerifyChoice(item_index=i["item_index"], choice=self.verify_choice if "candidates" in i else 0,
                         dosage_reread=self.reread.get(i["item_index"], i.get("dosage_as_read", "")))
            for i in items])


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
