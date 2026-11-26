"""
Lists the Groq models your API key can use right now, to pick an evaluation judge.

Run from the fin-crag folder with the venv active:
    python list_groq_models.py

Read-only: one request to Groq's public models endpoint, using GROQ_API_KEY from .env.
"""
import os

import httpx

from finrag import config  # noqa: F401  (loads .env)

NOT_CHAT = ("whisper", "guard", "tts", "playai", "orpheus", "embed", "distil")

resp = httpx.get(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
    timeout=20,
)
resp.raise_for_status()
models = sorted(m["id"] for m in resp.json()["data"])

print("Chat models (candidates for JUDGE_MODEL):")
for m in models:
    if not any(k in m.lower() for k in NOT_CHAT):
        note = "  <- same family as your generator (gpt-oss): avoid as judge" if "gpt-oss" in m else ""
        print(f"  {m}{note}")
print("\nOther models (audio, safety, etc.; not usable as judge):")
for m in models:
    if any(k in m.lower() for k in NOT_CHAT):
        print(f"  {m}")
