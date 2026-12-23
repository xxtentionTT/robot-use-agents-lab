import json, re, base64, io, time, sys, urllib.request
from PIL import Image

URL = "http://localhost:8000/v1/chat/completions"
VOCAB = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
         "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]
# scene: (indirect instruction, the two objects it means, objects on the table)
TASKS = json.load(open("tasks_indirect.json"))
FORM = re.compile(r"^pick up the (.+) and place it in the basket$")

VOCAB_LINE = ("The policy only knows these object names: " + ", ".join(VOCAB) + ". "
              "Use exactly one of these names in every command. ")
SYSTEM = ("You are the high-level planner of a robot arm. A low-level policy executes one command at a time and "
          "only understands commands of exactly this form: 'pick up the <object> and place it in the basket'. "
          "Break the user's request into such commands, in order. "
          'Answer with JSON only: {"subgoals": ["pick up the ... and place it in the basket", ...]}')


def image_url(path):
    img = Image.open(path).convert("RGB").resize((512, 512))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def score(reply, want):
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        subs = json.loads(m.group(0))["subgoals"]
    except Exception:
        return False, "no JSON", []
    objs = []
    for s in subs:
        f = FORM.match(s.strip().lower().rstrip("."))
        if not f:
            return False, "wrong form", subs
        objs.append(f.group(1))
    if any(o not in VOCAB for o in objs):
        return False, "unknown object name", subs
    if sorted(objs) != sorted(w.replace("_", " ") for w in want):
        return False, "wrong objects", subs
    return True, "ok", subs


def ask_msgs(messages, think=False, temperature=0.0):
    body = {"model": "qwen3.5-9b", "temperature": temperature, "max_tokens": 4096 if think else 512,
            "chat_template_kwargs": {"enable_thinking": think}, "messages": messages}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return out["choices"][0]["message"]["content"] or ""


def plan(scene, task, vocab, give_objects, check, temperature):
    system = SYSTEM + (" " + VOCAB_LINE if vocab else "")
    text = f"Request: {task['instruction']}"
    if give_objects:
        text += "\nObjects on the table: " + ", ".join(o.replace("_", " ") for o in task["on_table"])
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url(f"scenes/task{scene}.png")}},
                                         {"type": "text", "text": text}]}]
    t0 = time.time()
    reply = ask_msgs(msgs, temperature=temperature)
    ok, why, subs = score(reply, task["objects"])
    retried = False
    if check and why in ("no JSON", "wrong form", "unknown object name"):  # the harness can see these without knowing the answer
        retried = True
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": "That plan cannot be executed: every command must be exactly "
                  "'pick up the <object> and place it in the basket' with <object> one of: " + ", ".join(VOCAB) +
                  ". Answer again with JSON only."}]
        reply = ask_msgs(msgs, temperature=temperature)
        ok, why, subs = score(reply, task["objects"])
    return ok, why, subs, retried, time.time() - t0


SETTINGS = [("A image only", False, False, False), ("B + VLA name list", True, False, False),
            ("C + VLA name list + check", True, False, True), ("D + objects on table", False, True, False),
            ("E + objects on table + check", False, True, True)]
repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
out = open("runs/planner_v2.jsonl", "w")
for scene, task in TASKS.items():
    for name, vocab, give, check in SETTINGS:
        for r in range(repeats):
            ok, why, subs, retried, sec = plan(scene, task, vocab, give, check, 0.0 if r == 0 else 0.7)
            rec = {"scene": int(scene), "setting": name, "repeat": r, "ok": ok, "why": why,
                   "retried": retried, "subgoals": subs, "seconds": round(sec, 1)}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print(f"scene {scene} {name:30s} #{r} | {'对' if ok else '错'} ({why}){' [重问过]' if retried else ''} {sec:4.1f}s | {subs}")
out.close()
