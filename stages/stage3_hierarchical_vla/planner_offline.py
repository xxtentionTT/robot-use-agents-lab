import json, re, base64, io, time, sys, urllib.request
from PIL import Image

URL = "http://localhost:8000/v1/chat/completions"
VOCAB = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
         "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]
# scene: (indirect instruction, the two objects it means, objects on the table)
TASKS = json.load(open("tasks_indirect.json"))
FORM = re.compile(r"^pick up the (.+) and place it in the basket$")

SYSTEM = ("You are the high-level planner of a robot arm. A low-level policy executes one command at a time and "
          "only understands commands of exactly this form: 'pick up the <object> and place it in the basket'. "
          "Break the user's request into such commands, in order. "
          'Answer with JSON only: {"subgoals": ["pick up the ... and place it in the basket", ...]}')


def image_url(path):
    img = Image.open(path).convert("RGB").resize((512, 512))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(scene, task, think, give_objects, temperature):
    text = f"Request: {task['instruction']}"
    if give_objects:
        text += "\nObjects on the table: " + ", ".join(o.replace("_", " ") for o in task["on_table"])
    body = {"model": "qwen3.5-9b", "temperature": temperature, "max_tokens": 4096 if think else 512,
            "chat_template_kwargs": {"enable_thinking": think},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url(f"scenes/task{scene}.png")}},
                                                      {"type": "text", "text": text}]}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return out["choices"][0]["message"]["content"] or "", time.time() - t0, out["usage"]["completion_tokens"]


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


repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
out = open("runs/planner_offline.jsonl", "w")
for scene, task in TASKS.items():
    for think in (False, True):
        for give in (False, True):
            for r in range(repeats):
                reply, sec, ntok = ask(scene, task, think, give, 0.0 if r == 0 else 0.7)
                ok, why, subs = score(reply, task["objects"])
                rec = {"scene": int(scene), "think": think, "objects_given": give, "repeat": r, "ok": ok,
                       "why": why, "subgoals": subs, "seconds": round(sec, 1), "tokens": ntok}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
                print(f"scene {scene} think={'on ' if think else 'off'} objects={'yes' if give else 'no '} #{r} | "
                      f"{'对' if ok else '错'} ({why}) {sec:5.1f}s | {subs}")
out.close()
