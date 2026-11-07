# Sample prescriptions

20 synthetic handwritten prescriptions (marked "SAMPLE – NOT FOR MEDICAL USE"; no real patients).
The correct answer for each is in `../labels.json` (photos are matched by content, so names don't matter).

```bash
cd backend
python eval/run_eval.py --delay 30     # Groq free tier: ~1 prescription every 30 s
```

Result with Groq (`qwen/qwen3.8-27b`): **63 / 64 medicines fully correct (98.4%)**.
The one miss: `15.png`, Rifaximin `0+0+1` was read as `0+1+1`.
