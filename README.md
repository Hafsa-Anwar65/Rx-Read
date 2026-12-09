# RxRead

*Your prescription, explained. Your doses, remembered.*

Snap a photo of a handwritten prescription. RxRead reads it, checks every medicine against a real
database, explains the schedule in **English, Roman Urdu and Urdu**, asks for anything the doctor
didn't write, puts every dose in the calendar and tracks which doses were taken.

Built at GDG Karachi DevFest 2026.

```
photo ─► read ─► verify ─► review ─► ask missing days ─► calendar + reminders ─► dose tracker
```

## Features

| | |
|---|---|
| 📷 **Reads handwriting** | The AI (Grok or Gemini) transcribes each line; OpenCV cleans the photo first and a stronger pass retries unclear prescriptions |
| 💊 **Brand or generic names** | *Panadol* or *Paracetamol*, *Brufen* or *Ibuprofen*: 296 medicines incl. common eye drops (396 searchable names) with common misspellings |
| 🔢 **Dosing shorthand** | `1+0+1`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `AC/PC`, `p/c`, `x 5/7`, `2/52`, `2 puffs BD`, `apply BD`, "as advised", Roman Urdu and Urdu ("subah shaam", "کھانے کے بعد") |
| 📸 **Real phone photos** | Finds the paper, flattens it, removes shadows, then reads it twice (second look) |
| 🗣️ **3 languages** | Every instruction in English, Roman Urdu and Urdu, generated from the schedule so the words always match the reminders |
| ❓ **Asks what's missing** | No number of days written? The app asks: *"Panadol kitne din leni hai?"* |
| 📅 **Calendar** | One `.ics` file adds every dose, with an alarm, for exactly the right number of days |
| ✅ **Dose tracker** | Taken / skipped / missed, % taken, streaks, doses left, 7-day history |
| ⚠️ **Safety flags** | Two painkillers of the same type, methotrexate written daily, a medicine listed twice, drowsy medicines |
| 🔒 **Private** | The dose log stays on the phone; the server stores nothing |

## Project structure

```
rxread/
├── backend/               FastAPI API (Vercel)                       Person 3
│   ├── app.py             endpoints
│   ├── pipeline/
│   │   ├── graph.py       the LangGraph pipeline (below)
│   │   ├── llm.py         AI calls: Grok or Gemini (+ retries, few-shot examples)
│   │   ├── preprocess.py  OpenCV image cleanup
│   │   ├── dosing.py      rule-based parser for dosing codes
│   │   ├── retriever.py   fuzzy search in the medicine database
│   │   ├── safety.py      prescription-level safety flags
│   │   ├── translate.py   English / Roman Urdu / Urdu instructions
│   │   ├── calendar_ics.py  calendar file + Google Calendar links
│   │   └── tracker.py     dose tracker
│   ├── data/medicines.json
│   ├── eval/              accuracy test on 53 sample prescriptions
│   └── tests/             117 automated tests
├── mobile/                Flutter app (Android)                      Persons 2 & 4
└── data_cleaning/         builds medicines.json from a CSV           Person 5
```

## How accuracy works

```
photo ─► OpenCV cleanup ─► AI transcribes ─► rules parse dosing codes ─► fuzzy search in medicine DB
                ▲                                                                       │
                │                                                          AI picks from real candidates only
                │                                                                       │
                └──── retry once with stronger image pass ◄── any item low confidence? ◄─ validate + safety flags
                                                                                        │
                                                          user checks flagged items ─► reminders
```

| Layer | What it guarantees |
|---|---|
| Rules, not AI, for dosing codes | `1+0+1`, `BD`, `TDS`, `SOS`, `p/c`, `x 5 days` always mean the same thing |
| AI cross-check | If the AI's reading of the timing disagrees with the rules, the item is flagged |
| Medicine database | The app never shows a medicine name that isn't in the list |
| Verifier can only pick candidates | Misread names are matched to real medicines or marked "not recognised" |
| Page detection | A phone photo is cropped to the sheet of paper and flattened; shadows are removed on retry |
| Second look (with the photo) | The AI looks at the photo again, picks unclear names only from real candidates, and re-reads every dosage. A different second reading is flagged, never silently swapped |
| Close brands never auto-matched | "Nexim" could be Nexium or Nexum: the second look decides from the photo |
| Urdu & Roman Urdu dosing | "subah shaam", "khane ke baad", "aadhi goli", "صبح شام کھانے کے بعد" |
| Weekly / alternate-day doses | Never turned into daily reminders; flagged for the patient to set |
| Any phone photo | JPG, PNG, WEBP and iPhone HEIC; too-small photos get a "retake closer" message, dark or washed-out photos are flagged |
| Never crashes on a bad AI answer | Broken JSON is asked again once; duplicate / empty lines are dropped |
| Backup AI | With `LLM_FALLBACK`, a failing or rate-limited AI hands the scan to the backup and is skipped for a minute |
| Stays inside 60 s | A slow AI skips the optional steps and says so, instead of timing out |
| Real hospital slips | Printed form fields (BP, PR, saturation, weight, height) are ignored as vitals; several prescriptions on one page are kept apart by block; tests and referrals are returned separately |
| `1x4` style dosing | "1x4" = 1 dose 4 times a day, also "1 drop x4", "8 hrly", "4 times a day"; `x5d` / `x 5/7` stay durations |
| Template translations | The Urdu text always matches the reminders that are scheduled |
| Safety checks | Risky combinations get "Confirm with your pharmacist" |
| Confidence + flags | Anything uncertain says "Please check" |
| Review screen | Reminders can't start until every flagged item is checked, fixed or removed |

**Tested:** with the 221-medicine database, 583 deliberately misspelled names (*Nfedipine*, *Temozolamide*, …)
were never matched to the wrong medicine. Each one was either matched correctly or sent to the AI
verifier with the right answer among the candidates.

---

## 1. Backend (Person 3)

```bash
cd backend
pip install -r requirements.txt
copy .env.example .env               # then put your key in .env (Grok or Gemini)
uvicorn app:app --reload --host 0.0.0.0 --port 8000
python -m pytest -q                  # 117 tests, no API key needed
```

Try it: open `http://localhost:8000/demo`, or
`curl -F "file=@prescription.jpg" http://localhost:8000/scan`

**Deploy to Vercel:** push the repo to GitHub → vercel.com/new → import → **Root Directory = `backend`** →
add environment variables `LLM_PROVIDER` + `XAI_API_KEY` (or `GEMINI_API_KEY`) → Deploy → open `https://<your-app>.vercel.app/health`.

**Backup:** run locally and `ngrok http 8000`, then point the app at the ngrok URL.

### AI model

Two providers are built in. Choose one in `backend/.env` (copy `.env.example` to `.env`):

| Env variable | Default | |
|---|---|---|
| `LLM_PROVIDER` | whichever key is set | `grok` or `gemini` |
| `XAI_API_KEY` | | Grok key from console.x.ai (starts with `xai-`) |
| `GROK_MODEL` | `grok-4.7` | any Grok model that reads images, e.g. `grok-4.6` |
| `GEMINI_API_KEY` | | Gemini key from aistudio.google.com (starts with `AIza`) |
| `GEMINI_MODEL` | `gemini-3.5-flash` | `gemma-4-31b-it` also works |
| `GEMINI_FEW_SHOT` | `0` | `1` = show the AI 2 worked example prescriptions first (works for both providers) |
| `SECOND_LOOK` | `1` | `0` = skip the image-based double check (one AI call fewer per scan, less accurate) |
| `LLM_FALLBACK` | (none) | Backup AI if the main one is down or out of quota, e.g. `gemini` (its key must be set) |
| `SCAN_TIME_BUDGET` | `35` | Seconds after which no optional step (retry, second look) starts, so a scan ends inside Vercel's 60 s |

Each scan makes 2 AI calls (reading + second look). On Groq's free tier that is about 1 scan per minute;
a paid tier (or `SECOND_LOOK=0`) is faster. Rate limits and short server errors are retried automatically (after 2 s and 6 s). Scanning the same
photo again returns the cached answer instantly with no extra AI call. `/health` shows which provider is active.

Compare providers and models on the samples before choosing:

```bash
python eval/run_eval.py --only filled2 --provider grok
python eval/run_eval.py --only filled2 --provider gemini
python eval/run_eval.py --only filled2 --provider grok --few-shot
```

### Measuring accuracy

`backend/eval/labels.json` has the correct answer for 53 synthetic photos (191 medicines) and for the
real prescriptions in `backend/eval/real/` (patient names and doctor stamps blacked out).
`python eval/run_eval.py --only real` tests just the real ones. Add every new real prescription there.

```bash
cd backend
python eval/run_eval.py                 # the AI reads the photos (needs a key in .env)
python eval/run_eval.py --only filled2  # just one folder
python eval/run_eval.py --oracle        # no AI: checks rules + database + translations only
python eval/run_eval.py --images "D:\path\to\Samples (Training)" --delay 10
```

It prints every mistake and two scores: **fully correct** (name, times, when-needed, food and days all
right) and **correct or flagged** (mistakes the app at least asked the patient to check). The details are
saved to `eval/report.json`. If the same error happens twice in a row (wrong key, unknown model, quota),
it stops and says how to fix it. With perfect reading (`--oracle`) the pipeline gets **191/191**.

Run it after every prompt or database change. To add a sample, put the photo in `Samples (Training)`
and its answer in `labels.json`.

---

## 2. Mobile app (Persons 2 & 4)

```bash
cd mobile
flutter create --project-name rxread --org com.rxread --platforms android .
python setup_android.py              # adds notification permissions, receivers, desugaring
flutter pub get
flutter run --dart-define=API_BASE=https://<your-app>.vercel.app
```

Build an APK to install on phones: `flutter build apk --dart-define=API_BASE=https://<your-app>.vercel.app`

Do this in the **first 30 minutes**. Gradle's first build is slow.

**Screens:** Home (scan / gallery / 🧪 sample) → Review (check flagged items, change name, read aloud) →
Schedule (morning/afternoon/evening/night, reminders switch, Add to Calendar, ⋮ → test reminder in 1 minute).

Reminder times are in `lib/config.dart` (`slotTimes`).

### To connect (new backend features)

| Feature | What the app does |
|---|---|
| Ask for days | If a medicine has `ask_duration: true`, show its `duration_question` and a number input, then put the answer in `duration_days` |
| Calendar | Send the checked medicines to `POST /schedule.ics`, save the file and open it: every dose is added at once |
| Tracker | Save every **Taken** / **Skip** tap on the phone, send the log to `POST /tracker/summary`, show the result |
| Safety flags | Already shown: they arrive in each medicine's `flags` list |
| Tests & referrals | New `advice` list in `/scan`: each has `text`, `kind` (`test` / `referral` / `advice`) and an `explanation` in 3 languages (e.g. "OPG: poore munh aur daanton ka X-ray"). Show it as a separate "Tests / advice" card, no reminders |
| Several prescriptions on one page | `blocks` (top level) and `block` on each medicine / advice item. If `blocks > 1`, group by block and let the patient pick theirs |
| Page with only tests | `ok: true` with an empty `medicines` list and a `message`. Do not show an error screen |

---

## 3. Medicine database (Person 5)

Add rows to `data_cleaning/raw_medicines.csv` (brand, generic, category, purpose, forms, aliases), then:

```bash
cd data_cleaning && python clean_medicines.py
```

It fixes casing, strips strengths ("Brufen 400mg" → "Brufen", kept as an alias), merges duplicates and
writes `backend/data/medicines.json`. Misspellings doctors use go in `aliases` (separated by `;`).
Every generic name is searchable automatically, and "Diclofenac sodium" also matches plain "Diclofenac".

---

## API

| Method | Path | |
|---|---|---|
| GET | `/health` | Server status. Open before the demo to avoid a cold start |
| POST | `/scan` | Multipart `file` (photo, max 4 MB) → verified medicines |
| GET | `/demo` | Same response from built-in sample data, no AI key needed |
| GET | `/medicines/search?q=` | Search the medicine list (used by "Change name") |
| POST | `/schedule` | Checked medicines + days → end dates, instructions with days, `.ics` text, Google Calendar links |
| POST | `/schedule.ics` | Same input, returns only the `.ics` file |
| POST | `/tracker/summary` | Medicines + the phone's taken/skipped log → today's doses, missed, % taken, streaks, history |

### `/scan` response (one medicine)

```json
{
  "id": 0, "name": "Ibuprofen", "generic": "Ibuprofen", "purpose": "Pain and inflammation",
  "strength": "400mg", "form": "tablet", "dose": "1",
  "schedule": {"morning": true, "afternoon": false, "evening": false, "night": true, "when_needed": false},
  "food": "after", "duration_days": 5, "confidence": "medium",
  "flags": ["More than one of the same type (NSAID painkillers): Ibuprofen, Diclofenac. Confirm with your pharmacist"],
  "instructions": {"en": "Take 1 tablet in the morning and at night, after food, for 5 days.",
                   "roman_urdu": "1 goli subah aur raat ko, khanay ke baad, 5 din tak lein.", "urdu": "…"},
  "ask_duration": false, "duration_question": null
}
```

### Asking for the number of days

When the prescription doesn't say for how long, the medicine comes back with `"ask_duration": true` and a
`duration_question` in `en` / `roman_urdu` / `urdu` (*"Panadol kitne din leni hai? Prescription par din nahi
likhe."*). The top-level `ask_duration` is true if any medicine needs it. If "x 5 days" is written once under
the list, it is applied to every medicine with a "Please check" note.

### Calendar: `POST /schedule`

```json
{
  "medicines": [{"id": 0, "name": "Panadol", "dose": "1", "form": "tablet",
                 "schedule": {"morning": true, "night": true}, "food": "after", "duration_days": 5}],
  "start_date": "2026-11-08",
  "timezone": "Asia/Karachi",
  "slot_times": {"morning": "08:00", "night": "21:30"}
}
```

`start_date`, `timezone` and `slot_times` are optional. Each medicine × time of day becomes one repeating
event with an alarm, for exactly that many days. A time that has already passed today starts tomorrow.
"When needed" (SOS) medicines get no events. Medicines still sent with `duration_days: 0` repeat daily
and are listed in `missing_duration`.

### Dose tracker: `POST /tracker/summary`

The phone keeps the log; nothing is stored on the server. Every **Taken** / **Skip** tap saves
`{"medicine_id", "date", "slot", "status"}` (for an SOS medicine, `"slot": "when_needed"`).

```json
{
  "medicines": [{"id": 0, "name": "Panadol", "dose": "1", "form": "tablet",
                 "schedule": {"morning": true, "night": true}, "duration_days": 5,
                 "start_date": "2026-11-08", "created_at": "2026-11-08T14:30:00"}],
  "log": [{"medicine_id": 0, "date": "2026-11-08", "slot": "night", "status": "taken"}],
  "timezone": "Asia/Karachi"
}
```

Each dose comes back as `taken`, `skipped`, `missed` (more than 2 hours late, see `grace_minutes`), `due`
or `upcoming`, with a `dose_id`. Each medicine gets `adherence_percent`, `streak_days`, `doses_left`,
`next_dose` and `as_needed_taken`. There is also a 7-day `history` for a chart and a `summary` line in
3 languages (*"Panadol ki raat wali khuraak reh gayi. Samajh na aaye to pharmacist se poochein."*).

### Safety flags

Added to `flags`, never changing the schedule:

| Check | Example |
|---|---|
| Same type twice | Two NSAID painkillers, two blood thinners, two sleeping/anxiety medicines, two statins, Panadol + Panadol Extra |
| Weekly-only medicine written daily | Methotrexate `1+1+1` |
| Listed twice | The same medicine on two lines |
| Drowsiness (info only) | Alprazolam, tramadol, pregabalin, chlorpheniramine, … |

---

## Demo-day checklist

- [ ] `/health` shows `"ai_configured": true` and the right `ai_provider`
- [ ] `python eval/run_eval.py --only filled2` run with the real key, score noted for the pitch
- [ ] APK installed on the demo phone, notifications allowed
- [ ] Tested on 3+ real prescriptions (names blurred)
- [ ] "Known good" prescription photo saved on the phone as backup
- [ ] 🧪 sample button works (backup if the AI is slow)
- [ ] Calendar file opens on the demo phone
- [ ] Backup screen recording on a second device

## Disclaimer

RxRead explains what is written on a prescription. It does not give medical advice. Always confirm with
your doctor or pharmacist, especially for items marked for review.
