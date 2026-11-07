# RxRead

Snap a prescription → AI reads it → schedule in English / Roman Urdu / Urdu → dose reminders.

*Your prescription, explained. Your doses, remembered.*

```
rxread/
├── backend/         FastAPI + LangGraph accuracy pipeline (deploy to Vercel)
├── mobile/          Flutter app (Android)
└── data_cleaning/   Python script that builds the medicine database
```

## How accuracy works

```
photo ─► OpenCV cleanup ─► Gemini transcribes ─► rules parse dosing codes ─► fuzzy search in medicine DB
                ▲                                                                       │
                │                                                          AI picks from real candidates only
                │                                                                       │
                └──── retry once with stronger image pass ◄── any item low confidence? ◄─ validate + flag
                                                                                        │
                                                          user checks flagged items ─► reminders
```

| Layer | What it guarantees |
|---|---|
| Rules, not AI, for dosing codes | `1+0+1`, `BD`, `TDS`, `HS`, `SOS`, `AC/PC`, `x5/7` always mean the same thing |
| AI cross-check | If the AI's reading of the timing disagrees with the rules, the item is flagged |
| Medicine database | The app never shows a medicine name that isn't in the list |
| Verifier can only pick candidates | Misread names are matched to real medicines or marked "not recognised" |
| Template translations | Urdu text always matches the reminders that are scheduled |
| Confidence + flags | Anything uncertain says "Please check" / "Confirm with pharmacist" |
| Review screen | Reminders can't start until every flagged item is checked, fixed or removed |

## 1. Backend (Person 3)

```bash
cd backend
pip install -r requirements.txt
export GEMINI_API_KEY=...            # from aistudio.google.com
uvicorn app:app --reload --host 0.0.0.0 --port 8000
python -m pytest -q                  # 31 tests, no API key needed
```

Try it: open `http://localhost:8000/demo`, or
`curl -F "file=@prescription.jpg" http://localhost:8000/scan`

**Deploy to Vercel:** push the repo to GitHub → vercel.com/new → import → **Root Directory = `backend`** →
add environment variable `GEMINI_API_KEY` → Deploy → open `https://<your-app>.vercel.app/health`.

`GEMINI_MODEL` (optional env var) switches the model without code changes. Default: `gemini-3.5-flash`.

**Backup:** run locally and `ngrok http 8000`, then point the app at the ngrok URL.

### Measuring accuracy on the sample prescriptions

`backend/eval/labels.json` has the correct answer for all 53 photos in `Samples (Training)` (191 medicines).
`eval/run_eval.py` runs every photo through the real pipeline and prints what was read wrong:

```bash
cd backend
python eval/run_eval.py                 # Gemini reads the photos (needs GEMINI_API_KEY)
python eval/run_eval.py --only filled2  # just one folder
python eval/run_eval.py --oracle        # no AI: checks rules + database + translations only
```

It reports "fully correct" (name, times, when-needed, food, days all right) and "correct or flagged"
(mistakes the app at least asked the patient to check). Run it after every prompt or database change.
To add a new sample, put the photo in `Samples (Training)` and add its answer to `labels.json`.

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

**Screens:** Home (scan / gallery / 🧪 sample) → Review (check flagged items, change name, read aloud) → Schedule (morning/afternoon/evening/night, reminders switch, Add to Calendar, ⋮ → test reminder in 1 minute).

Reminder times are in `lib/config.dart` (`slotTimes`).

## 3. Medicine database (Person 5)

Add rows to `data_cleaning/raw_medicines.csv` (brand, generic, category, purpose, forms, aliases), then:

```bash
cd data_cleaning && python clean_medicines.py
```

It fixes casing, strips strengths ("Brufen 400mg" → "Brufen", kept as an alias), merges duplicates and writes `backend/data/medicines.json`.
Common misspellings doctors use can go in `aliases` (separated by `;`).

## API

| Method | Path | |
|---|---|---|
| GET | `/health` | Server status. Open before the demo to avoid a cold start |
| POST | `/scan` | Multipart `file` (photo, max 4 MB) → verified medicines |
| GET | `/demo` | Same response from built-in sample data, no AI key needed |
| GET | `/medicines/search?q=` | Search the medicine list (used by "Change name") |
| POST | `/schedule` | Checked medicines + days → end dates, instructions with days, `.ics` text and Google Calendar links |
| POST | `/tracker/summary` | Medicines + the phone's taken/skipped log → today's doses, missed doses, % taken, streaks, history |
| POST | `/schedule.ics` | Same input, returns the `.ics` file: open it once to add every dose to the calendar |

### Dose tracker

The phone keeps the log (nothing is stored on the server). Every time the patient taps
**Taken** or **Skip**, the app saves `{"medicine_id", "date", "slot", "status"}` (for an SOS medicine,
`"slot": "when_needed"`). To show the tracker screen it sends the medicines and the log:

```json
{
  "medicines": [{"id": 0, "name": "Panadol", "dose": "1", "form": "tablet",
                 "schedule": {"morning": true, "night": true}, "duration_days": 5,
                 "start_date": "2026-11-08", "created_at": "2026-11-08T14:30:00"}],
  "log": [{"medicine_id": 0, "date": "2026-11-08", "slot": "night", "status": "taken"}],
  "timezone": "Asia/Karachi"
}
```

Each dose comes back as `taken`, `skipped`, `missed` (more than 2 hours late, see `grace_minutes`),
`due` or `upcoming`, with a `dose_id`. Each medicine gets `adherence_percent`, `streak_days`,
`doses_left` and `next_dose`. There is also a 7-day `history` for a chart and a `summary` line in
English / Roman Urdu / Urdu ("Panadol ki raat wali khuraak reh gayi...").

### Switching the AI model

`GEMINI_MODEL=gemma-4-31b-it` also works (Gemma models get the JSON format through the prompt).
Compare models on the samples before switching: `python eval/run_eval.py --model gemma-4-31b-it`.

### Asking for the number of days

When the prescription doesn't say for how long, each such medicine comes back with
`"ask_duration": true` and a `duration_question` in `en` / `roman_urdu` / `urdu`
(e.g. *"Panadol kitne din leni hai? Prescription par din nahi likhe."*). The top-level
`ask_duration` is true if any medicine needs it. The app asks the patient, puts the answer
in `duration_days`, and sends the medicines to `/schedule`:

```json
{
  "medicines": [{"id": 0, "name": "Panadol", "dose": "1", "form": "tablet",
                 "schedule": {"morning": true, "night": true}, "food": "after", "duration_days": 5}],
  "start_date": "2026-11-08",
  "timezone": "Asia/Karachi",
  "slot_times": {"morning": "08:00", "night": "21:30"}
}
```

`start_date`, `timezone` and `slot_times` are optional. Each medicine × time of day becomes one
repeating event with an alarm, for exactly that many days. "When needed" (SOS) medicines get no
events. Medicines still sent with `duration_days: 0` repeat daily and are listed in `missing_duration`.

## Demo-day checklist

- [ ] `/health` shows `"ai_configured": true`
- [ ] APK installed on the demo phone, notifications allowed
- [ ] Tested on 3+ real prescriptions (names blurred)
- [ ] "Known good" prescription photo saved on the phone as backup
- [ ] 🧪 sample button works (backup if the AI is slow)
- [ ] Backup screen recording on a second device
