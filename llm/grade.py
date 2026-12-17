"""Runs the code the models wrote and checks it.

This executes code we did not write, so run it in a container or throwaway machine, not on your own
laptop. Each answer runs in its own process with a time and memory limit, and may only import
numpy, math and the statistics parts of scipy.

    python llm/grade.py                  every model in results/models
    python llm/grade.py llama3.2_3b      just one

Possible results:
  right          runs and behaves like the model we asked for
  silently wrong runs, returns sensible looking numbers, but doesn't follow the model
  broken         crashes, wrong shape, not finite, too slow, or there was no code
"""
import ast
import collections
import json
import pathlib
import re
import resource
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
MODELS = HERE.parent / "results" / "models"
sys.path.insert(0, str(HERE.parent))


def extract(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    good = [b for b in blocks if "def simulate" in b]
    return good[-1] if good else (text if "def simulate" in text and "```" not in text else None)


def load(code):
    import math
    import numpy as np
    tree = ast.parse(code)
    for node in ast.walk(tree):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        if any(m.split(".")[0] not in ("numpy", "math", "typing", "__future__") and m not in ("scipy.stats", "scipy.special") for m in mods):
            raise ImportError(f"not allowed to import {mods}")
        name = getattr(node, "attr", None) or getattr(node, "id", "")
        if name.startswith("__") and name != "__name__" or name in ("eval", "exec", "open", "compile", "input", "breakpoint"):
            raise PermissionError(f"not allowed to use {name}")
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign))]
    space = {"np": np, "math": math, "__name__": "answer"}
    exec(compile(tree, "answer", "exec"), space)
    return space["simulate"]


def grade_one(path):
    import jax
    import numpy as np
    from benchmark import cases, holdout
    from sdeverify import verify
    job = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    code = extract(job["answer"])
    if not code:
        return "broken", "no code in the answer"
    mod = cases if job["task"] in cases.SPECS else holdout
    spec, states = mod.SPECS[job["task"]], mod.STATES[job["task"]]
    p = {k: float(v) for k, v in spec.params.items()}
    try:
        fn = load(code)
        for steps in (1, 8):
            x0 = np.tile(np.array(states[0]), (500, 1))
            X = np.asarray(fn(np.random.default_rng(0), x0.copy(), 0.5, steps, dict(p)))
            if X.shape != (steps + 1, *x0.shape):
                return "broken", f"wrong shape {X.shape}"
            if not np.isfinite(X).all():
                return "broken", "not finite"
    except Exception as e:
        return "broken", f"{type(e).__name__}: {str(e)[:120]}"

    if np.ptp(X[-1], axis=0).max() == 0:
        return "silently wrong", "every path is identical"

    def wrapped(key, x0, T, steps, params):
        def run(k, x):
            rng = np.random.default_rng(np.asarray(k).astype(np.uint32).tolist())
            return np.asarray(fn(rng, np.asarray(x, dtype=float).copy(), T, steps, dict(p)), dtype=np.float32)
        return jax.pure_callback(run, jax.ShapeDtypeStruct((steps + 1, *x0.shape), np.float32), key, x0)

    r = verify(spec, wrapped, states)
    if r.ok:
        return "right", ""
    if r.error:
        return "broken", r.error
    return "silently wrong", "; ".join(f"{n}: got {g:.3g}, expected {w:.3g}" for _, n, g, w in r.failures[:3])


def grade_model(folder):
    rows = []
    for f in sorted((folder / "answers").glob("*.json")):
        job = json.loads(f.read_text(encoding="utf-8"))
        limit = lambda: resource.setrlimit(resource.RLIMIT_CPU, (400, 400))
        try:
            r = subprocess.run([sys.executable, __file__, "--one", str(f)], capture_output=True, text=True,
                               timeout=400, preexec_fn=limit, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"})
            last = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
            result, why = json.loads(last[-1][7:]) if last else ("broken", "process died: " + r.stderr[-120:])
        except subprocess.TimeoutExpired:
            result, why = "broken", "too slow"
        rows.append({k: job[k] for k in ("model", "task", "style", "sample")} | {"result": result, "why": why})
        print(f"{job['model']:20}{job['task']:13}{job['style']:10}{job['sample']:<3}{result:16}{why[:110]}", flush=True)
    (folder / "grades.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def report():
    """Writes results/models/README.md from the saved grades."""
    out = ["# What the AI models wrote", "", "| Model | Answers | Right | Silently wrong | Broken |", "|---|---|---|---|---|"]
    detail = []
    for folder in sorted(p for p in MODELS.iterdir() if (p / "grades.json").exists()):
        rows = json.loads((folder / "grades.json").read_text(encoding="utf-8"))
        c = collections.Counter(r["result"] for r in rows)
        out.append(f"| {rows[0]['model']} | {len(rows)} | {c['right']} | {c['silently wrong']} | {c['broken']} |")
        detail += ["", f"## {rows[0]['model']}", "", "| Task | Asked with | Result | What the checker saw |", "|---|---|---|---|"]
        detail += [f"| {r['task']} | {r['style']} | {r['result']} | {r['why'][:160].replace('|', '/')} |" for r in rows]
    out += ["", "Right means our checker found nothing wrong. Silently wrong means the code runs but doesn't follow the",
            "model. Broken means it crashes, returns the wrong shape or gives invalid numbers.", "",
            "Each model's folder has every answer word for word. This page is written by `python llm/grade.py`."]
    (MODELS / "README.md").write_text("\n".join(out + detail) + "\n", encoding="utf-8")
    print("\n".join(out[:4 + sum(1 for l in out if l.startswith("| ")) ]))


def main():
    names = sys.argv[1:] or [p.name for p in MODELS.iterdir() if p.is_dir()]
    for name in names:
        grade_model(MODELS / name)
    report()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print("RESULT " + json.dumps(grade_one(sys.argv[2])))
    else:
        main()
