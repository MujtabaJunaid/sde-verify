"""Asks the questions on Groq's playground page, so you don't need an API key in any script.

1. Sign in at console.groq.com, open the playground and pick a model. Check the settings on the right.
   We used temperature 1, medium reasoning and 6000 max completion tokens.
2. Run this and paste what it prints into the browser console (F12) on that page:

       python llm/groq_page.py script --samples 1

   It asks one question at a time with a pause in between, to stay inside the free limits. When it's
   done, the page turns into plain text with all the answers.
3. Copy that text into a file and save the answers:

       python llm/groq_page.py save copied.txt --model openai/gpt-oss-120b --folder gpt-oss-120b

Every answer carries a fingerprint made on the page. If a copy doesn't match, it isn't saved
and you get told which one. You also get a warning if an answer looks cut off.
"""
import argparse
import ast
import hashlib
import json
import pathlib
import re

from tasks import TASKS, prompt

JS = r"""(async () => {
  const QUESTIONS = __QUESTIONS__;
  const wait = s => new Promise(r => setTimeout(r, s * 1000));
  const seen = e => e.offsetParent !== null;
  const button = name => [...document.querySelectorAll('button')].filter(b => seen(b) && b.textContent.trim().startsWith(name))[0];
  const box = () => [...document.querySelectorAll('textarea')].filter(e => seen(e) && /user message/i.test(e.placeholder || '')).pop();
  const code = () => [...document.querySelectorAll('pre, code')].filter(seen).map(e => e.textContent)
    .filter(t => /def simulate/.test(t) && !/from groq import/.test(t)).pop() || '';
  const sha = async t => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(t)))]
    .map(b => b.toString(16).padStart(2, '0')).join('').slice(0, 16);
  const out = window.groqAnswers = window.groqAnswers || {};
  window.groqStatus = 'running';
  for (const [key, text] of Object.entries(QUESTIONS)) {
    if (out[key]) continue;
    button('Clear').click(); await wait(1.5);
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(box(), text);
    box().dispatchEvent(new Event('input', {bubbles: true})); await wait(1);
    if (box().value !== text) { window.groqStatus = 'stopped: the question did not go in: ' + key; return; }
    button('Submit').click();
    let last = '', same = 0;                 // wait until the answer has stopped growing for 6 seconds
    for (let s = 0; s < 120 && !(same >= 6 && /Latency/.test(document.body.innerText)); s++) {
      await wait(1); const now = code(); same = now && now === last ? same + 1 : 0; last = now;
    }
    if (!last) { window.groqStatus = 'stopped: no code for ' + key; return; }
    out[key] = last; window.groqStatus = Object.keys(out).length + ' done'; await wait(15);
  }
  const page = document.createElement('article');
  for (const [key, text] of Object.entries(out)) {
    const p = document.createElement('p');
    p.textContent = '#### ' + key + ' ' + await sha(text) + ' ' + text.replace(/ {2,}/g, m => '{{' + m.length + '}}').replace(/\n/g, '¶');
    page.appendChild(p);
  }
  document.body.replaceChildren(page); window.groqStatus = 'finished';
})().catch(e => { window.groqStatus = 'stopped: ' + e.message; });"""


def script(samples, only):
    ask = {f"{t}|{s}|{i}": prompt(t, s) for i in range(samples) for t in TASKS for s in ("equation", "words")
           if not only or f"{t}|{s}" in only}
    return JS.replace("__QUESTIONS__", json.dumps(ask))


def save(text, model, folder):
    out = pathlib.Path(__file__).resolve().parent.parent / "results" / "models" / folder / "answers"
    out.mkdir(parents=True, exist_ok=True)
    good, bad = 0, []
    for line in text.splitlines():
        m = re.match(r"#### (\w+)\|(\w+)\|(\d+) ([0-9a-f]{16}) (.*)", line)
        if not m:
            continue
        task, style, i, want, body = m.groups()
        code = re.sub(r"\{\{(\d+)\}\}", lambda k: " " * int(k[1]), body).replace("¶", "\n")
        if not any(hashlib.sha256((code + end).encode()).hexdigest()[:16] == want for end in ("", "\n")):
            bad.append(f"{task} {style} {i}: the copy doesn't match the page")
            continue
        if not complete(code):
            print(f"{task} {style} {i}: saved, but the code doesn't parse. Look at the page and see if it was cut off.")
        (out / f"{task}__{style}__{i}.json").write_text(json.dumps({
            "model": model, "task": task, "style": style, "sample": int(i), "options": "Groq playground",
            "prompt": prompt(task, style), "answer": f"```python\n{code}\n```"}, indent=1), encoding="utf-8")
        good += 1
    print(f"Saved {good} answers to {out}.")
    for b in bad:
        print("Not saved:", b)


def complete(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("script")
    a.add_argument("--samples", type=int, default=1)
    a.add_argument("--only", nargs="*", help='for example "OU|equation"')
    b = sub.add_parser("save")
    b.add_argument("file")
    b.add_argument("--model", required=True)
    b.add_argument("--folder", required=True)
    args = ap.parse_args()
    if args.do == "script":
        print(script(args.samples, args.only))
    else:
        save(pathlib.Path(args.file).read_text(encoding="utf-8"), args.model, args.folder)
