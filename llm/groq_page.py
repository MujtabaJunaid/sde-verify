"""Asks the questions on Groq's playground page, so you don't need an API key in any script.

1. Sign in at console.groq.com, open the playground and pick a model. On the right, set max
   completion tokens to 6000 and leave the rest as Groq sets it for that model. The script stops if the
   model or the token limit is wrong.
2. Run this and paste what it prints into the browser console (F12) on that page:

       python llm/groq_page.py script --model openai/gpt-oss-120b --first 0 --last 9

   It asks one question a minute. If Groq says you've hit a limit, it waits three minutes and tries the
   same question again, so it can run for days. Answers are kept in the browser, so nothing is lost if
   the page reloads. Just paste the script again and it carries on.
3. To get the answers, open a second Groq tab and paste what this prints. The page turns into
   a block of text:

       python llm/groq_page.py show --model openai/gpt-oss-120b

4. Copy that text into a file and save the answers:

       python llm/groq_page.py save copied.txt --model openai/gpt-oss-120b --folder gpt-oss-120b

The text is compressed and carries a fingerprint made on the page. If your copy doesn't match it,
nothing is saved. If a model finishes without writing any code, we keep that too and it
counts as broken. We only ask again when Groq itself failed to answer. If that happens, look at
window.groqLog: a refusal takes a fraction of a second. If it took many, the model ran out of room and it
should count as broken.
"""
import argparse
import ast
import base64
import gzip
import hashlib
import json
import pathlib
import re
import zlib

from tasks import RULES, TASKS, prompt

JS = r"""(async () => {
  const MODEL = __MODEL__, FIRST = __FIRST__, LAST = __LAST__, RULES = __RULES__;
  const TASKS = __TASKS__;
  const STORE = 'sde|' + MODEL;
  performance.setResourceTimingBufferSize(20000);
  let tick; try { tick = new Worker(URL.createObjectURL(new Blob(['onmessage = e => setTimeout(() => postMessage(e.data[0]), e.data[1])']))); } catch (e) {}
  const waiting = {}; let n = 0;             // a worker's clock keeps going when the tab is in the background
  if (tick) { tick.onmessage = e => { waiting[e.data](); delete waiting[e.data]; }; tick.onerror = () => { tick = null; }; }
  const wait = s => new Promise(r => { if (tick) { waiting[++n] = r; tick.postMessage([n, s * 1000]); } setTimeout(r, s * 1000); });
  const draw = window.requestAnimationFrame.bind(window);   // Chrome stops drawing hidden tabs, so answers never show up
  window.requestAnimationFrame = f => { let done; const go = () => { if (!done) { done = true; f(performance.now()); } }; wait(0.1).then(go); return draw(go); };
  const seen = e => e.offsetParent !== null;
  const button = name => [...document.querySelectorAll('button')].filter(b => seen(b) && b.textContent.trim().startsWith(name))[0];
  const box = () => [...document.querySelectorAll('textarea')].filter(e => seen(e) && /user message/i.test(e.placeholder || '')).pop();
  const code = () => [...document.querySelectorAll('pre, code')].filter(seen).map(e => e.textContent)
    .filter(t => /def simulate/.test(t) && !/from groq import/.test(t)).pop() || '';
  const text = () => document.body.innerText;
  const load = () => JSON.parse(localStorage.getItem(STORE) || '{}');
  const say = t => { window.groqStatus = new Date().toLocaleTimeString() + ' ' + Object.keys(load()).length + ' saved, ' + t; };
  const log = window.groqLog = window.groqLog || [];
  const question = (t, style) => {
    const [state, params, eq, words] = TASKS[t];
    return (style === 'equation' ? 'Simulate this stochastic differential equation (Ito convention):\n' + eq : 'Simulate this model:\n' + words)
      + '\n\n' + RULES.replaceAll('{d}', state.split(',').length).replaceAll('{state}', state).replaceAll('{params}', params);
  };
  const ask = async q => {
    button('Clear').click(); await wait(1.5);
    if (code() || /Latency/.test(text())) throw Error('the old answer is still on the page');
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(box(), q);
    box().dispatchEvent(new Event('input', {bubbles: true})); await wait(1);
    if (box().value !== q) throw Error('the question did not go in');
    if (!text().includes('max_completion_tokens=6000') || !text().includes('model="' + MODEL + '"')) throw Error('wrong model or token limit');
    button('Submit').click();
    let last = '', same = 0;                 // done when Groq shows the latency and nothing has changed for 6 seconds
    for (let s = 0; s < 45; s++) {
      await wait(1); const now = code(); same = now === last && /Latency/.test(text()) ? same + 1 : 0; last = now;
      if (same >= 6 && (last || !/rate.?limit|too many requests|try again|quota|overloaded/i.test(text())))
        return last || 'NO CODE\n' + text().slice(0, 3000);
    }
    // a refusal from Groq takes a fraction of a second, a model that ran out of room takes many
    const took = performance.getEntriesByType('resource').filter(e => /chat\/completions/.test(e.name)).pop()?.duration;
    log.push(new Date().toLocaleTimeString() + ' no answer, the request took ' + Math.round(took) + ' ms');
    return null;
  };
  const me = window.groqRun = Math.random();   // pasting the script again replaces the old run
  for (let i = FIRST; i <= LAST; i++) for (const t of Object.keys(TASKS)) for (const style of ['equation', 'words']) {
    const key = [t, style, i].join('|');
    while (!load()[key]) {
      if (window.groqRun !== me) return;
      say('asking ' + key);
      const answer = await ask(question(t, style));
      if (answer) { localStorage.setItem(STORE, JSON.stringify({...load(), [key]: answer})); say('resting'); await wait(50); }
      else { say('Groq did not answer, trying again in three minutes'); await wait(180); }
    }
  }
  say('finished');
})().catch(e => { window.groqStatus = 'stopped: ' + e.message; }); 'started'"""

SHOW = r"""(async () => {
  const raw = localStorage.getItem('sde|' + __MODEL__) || '{}';
  const small = new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());
  const text = btoa(Array.from(small, x => String.fromCharCode(x)).join(''));
  const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(raw)))].map(x => x.toString(16).padStart(2, '0')).join('');
  const page = document.createElement('article');
  ['SHA:' + sha, ...text.match(/.{1,60}/g).map((t, i) => 'Q' + String(i).padStart(5, '0') + ':' + t + ':Q')]
    .forEach(t => { const p = document.createElement('p'); p.textContent = t; page.appendChild(p); });
  document.body.replaceChildren(page); return Object.keys(JSON.parse(raw)).length + ' answers on the page';
})()"""

# What Groq sets for each model, apart from the token limit, which is ours.
OPTIONS = {"openai/gpt-oss-120b": {"temperature": 1, "top_p": 1, "reasoning_effort": "medium"},
           "qwen/qwen3.8-27b": {"temperature": 0.6, "top_p": 0.95, "reasoning_effort": "default"}}


def script(model, first, last):
    js = JS
    for name, value in {"MODEL": model, "FIRST": first, "LAST": last, "RULES": RULES, "TASKS": TASKS}.items():
        js = js.replace(f"__{name}__", json.dumps(value))
    return js


def unpack(text):
    parts = dict(re.findall(r"Q(\d{5}):([A-Za-z0-9+/=]+):Q", text))
    try:
        raw = gzip.decompress(base64.b64decode("".join(parts[k] for k in sorted(parts))))
    except (ValueError, OSError, EOFError, zlib.error):
        raw = b""
    if hashlib.sha256(raw).hexdigest() != re.search(r"SHA:([0-9a-f]{64})", text)[1]:
        raise SystemExit("The copy doesn't match the page, so nothing was saved. Copy it again.")
    return json.loads(raw)


def save(text, model, folder):
    out = pathlib.Path(__file__).resolve().parent.parent / "results" / "models" / folder / "answers"
    out.mkdir(parents=True, exist_ok=True)
    answers = unpack(text)
    for key, code in answers.items():
        task, style, i = key.split("|")
        wrote_code = not code.startswith("NO CODE\n")
        if not (wrote_code and complete(code)):
            print(f"{task} {style} {i}: saved, but it isn't working Python. Have a look at it.")
        (out / f"{task}__{style}__{i}.json").write_text(json.dumps({
            "model": model, "task": task, "style": style, "sample": int(i), "options": {"where": "Groq playground", **OPTIONS[model], "max_completion_tokens": 6000},
            "prompt": prompt(task, style), "answer": f"```python\n{code}\n```" if wrote_code else code}, indent=1), encoding="utf-8")
    print(f"Saved {len(answers)} answers to {out}.")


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
    a.add_argument("--model", required=True)
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--last", type=int, default=0)
    c = sub.add_parser("show")
    c.add_argument("--model", required=True)
    b = sub.add_parser("save")
    b.add_argument("file")
    b.add_argument("--model", required=True)
    b.add_argument("--folder", required=True)
    args = ap.parse_args()
    if args.do == "script":
        print(script(args.model, args.first, args.last))
    elif args.do == "show":
        print(SHOW.replace("__MODEL__", json.dumps(args.model)))
    else:
        save(pathlib.Path(args.file).read_text(encoding="utf-8"), args.model, args.folder)
