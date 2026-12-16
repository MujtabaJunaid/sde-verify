"""Asks your local Ollama models to write the simulators and saves their answers.

Run it on the machine where Ollama is running:

    python llm/generate.py                 one answer per question, for a first look
    python llm/generate.py --samples 10    the full run

Answers go to results/models/<model name>/answers. It only saves text, it never runs the code the models write. You can stop it any time with Ctrl+C
and start it again later. It picks up where it left off.
"""
import argparse
import json
import pathlib
import time
import urllib.request

from tasks import TASKS, prompt

URL = "http://localhost:11434"


def call(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="default: every chat model you have installed")
    ap.add_argument("--samples", type=int, default=1)
    a = ap.parse_args()
    try:
        found = {m["name"]: m["digest"] for m in call("/api/tags")["models"]}
    except OSError:
        raise SystemExit("Can't reach Ollama. Open the Ollama app and try again.")
    models = a.models or [m for m in found if "embed" not in m]
    out = pathlib.Path(__file__).resolve().parent.parent / "results" / "models"
    jobs = [(m, t, s, i) for m in models for i in range(a.samples) for t in TASKS for s in ("equation", "words")]
    print(f"Models: {', '.join(models)}. {len(jobs)} questions in total.", flush=True)
    for n, (m, t, s, i) in enumerate(jobs, 1):
        f = out / m.replace(":", "_").replace("/", "_") / "answers" / f"{t}__{s}__{i}.json"
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        options = {"temperature": 0.7, "seed": i, "num_ctx": 8192, "num_predict": 6000}
        try:
            r = call("/api/chat", {"model": m, "stream": False, "options": options,
                                   "messages": [{"role": "user", "content": prompt(t, s)}]})
        except OSError as e:
            print(f"[{n}/{len(jobs)}] {m} {t} {s}: failed ({e}), will retry next time", flush=True)
            continue
        f.write_text(json.dumps({
            "model": m, "digest": found.get(m), "task": t, "style": s, "sample": i, "options": options,
            "prompt": prompt(t, s), "answer": r["message"]["content"], "stopped_because": r.get("done_reason"),
            "seconds": round(time.time() - start, 1), "tokens": r.get("eval_count")}, indent=1), encoding="utf-8")
        print(f"[{n}/{len(jobs)}] {m} {t} {s}: {time.time() - start:.0f}s", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
