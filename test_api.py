"""Quick API test — tries multiple model names to find one that works."""
import os
from dotenv import load_dotenv
load_dotenv()

import anthropic
client = anthropic.Anthropic()

models_to_try = [
    "claude-3-haiku-20240307",
    "claude-3-5-haiku-20241022",
    "claude-3-5-sonnet-20241022",
    "claude-sonnet-4-5-20250514",
    "claude-3-5-sonnet-latest",
    "claude-sonnet-4-6",
]

for m in models_to_try:
    try:
        r = client.messages.create(
            model=m, max_tokens=20,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
        print(f"SUCCESS  model={m}  reply={r.content[0].text}")
        break
    except Exception as e:
        print(f"FAIL     model={m}  error={type(e).__name__}: {e}")
