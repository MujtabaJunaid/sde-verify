"""Reads answers out of the Ollama desktop app, for when you asked the questions there by hand.

    python llm/from_app.py path/to/db.sqlite

Make a copy of db.sqlite (and db.sqlite-wal next to it) first and point this at the copy.
It only picks up chats whose question matches one of ours word for word and ignores the rest.
The app doesn't tell us the random seed or temperature it used, so these runs can't be repeated exactly.
"""
import collections
import json
import pathlib
import sqlite3
import sys

from tasks import TASKS, prompt

out = pathlib.Path(__file__).resolve().parent.parent / "results" / "models"
ours = {prompt(t, s).strip(): (t, s) for t in TASKS for s in ("equation", "words")}
chats = collections.defaultdict(list)
for chat, role, text, model in sqlite3.connect(sys.argv[1]).execute(
        "select chat_id, role, content, model_name from messages order by id"):
    chats[chat].append((role, text, model))
seen = collections.Counter()
for msgs in chats.values():
    if len(msgs) != 2 or msgs[0][1].replace("\r\n", "\n").strip() not in ours:
        continue
    (t, s), model = ours[msgs[0][1].replace("\r\n", "\n").strip()], msgs[1][2]
    i = seen[model, t, s]
    seen[model, t, s] += 1
    folder = out / model.replace(":", "_").replace("/", "_") / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{t}__{s}__{i}.json").write_text(json.dumps({
        "model": model, "task": t, "style": s, "sample": i, "options": "Ollama app defaults",
        "prompt": prompt(t, s), "answer": msgs[1][1]}, indent=1), encoding="utf-8")
print(f"Saved {sum(seen.values())} answers.")
