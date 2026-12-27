"""A tiny, offline example of a persistent GPU Lab engine adapter."""

import json
import sys


# Load your model or initialize a client once here.
def predict(text):
    if "invoice" in text.lower():
        return "billing"
    if "delivery" in text.lower():
        return "shipping"
    return "account"


for line in sys.stdin:
    request = json.loads(line)
    try:
        answer = predict(request["input"])
        reply = {"id": request["id"], "output": answer}
    except Exception:
        reply = {"id": request["id"], "error": True}
    # stdout is the protocol channel. Keep all diagnostic messages off it.
    print(json.dumps(reply, allow_nan=False), flush=True)
