"""打印某次运行最后几次模型调用的回复内容（DeepSeek 原始流 + Codex 收到的版本），用来查"agent 没说话就结束"的原因。
用法: python3 last_exchanges.py <run_dir> [n=3]
只读 codex_responses/exchange_*/response*.body.gz，不读请求（请求里有完整上下文和图片），不含任何 key。"""
import gzip, json, pathlib, sys
run = pathlib.Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
ex = sorted((run / "codex_responses").glob("exchange_*"))[-n:]


def sse(path):
    out = []
    for line in gzip.open(path, "rt", errors="replace"):
        line = line.strip()
        if line.startswith("data:"):
            body = line[5:].strip()
            if body and body != "[DONE]":
                try:
                    out.append(json.loads(body))
                except Exception:
                    out.append({"_raw": body[:300]})
    return out


for e in ex:
    meta = json.loads((e / "meta.json").read_text())
    print(f"\n######## {e.name}  status={meta.get('status')}  usage={json.dumps(meta.get('usage'))}")
    raw = e / (meta.get("response_path") or "response.body.gz")
    if raw.exists():
        content, reasoning, calls, finish = [], [], {}, None
        for ev in sse(raw):
            for ch in ev.get("choices", []) or []:
                d = ch.get("delta") or {}
                if d.get("content"): content.append(d["content"])
                if d.get("reasoning_content"): reasoning.append(d["reasoning_content"])
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "args": ""})
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["args"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
        print("[DeepSeek 原始] finish_reason =", finish)
        r = "".join(reasoning)
        print(f"  推理（共 {len(r)} 字，末尾 1200 字）:", r[-1200:].replace("\n", " "))
        print("  正文:", repr("".join(content)[:1500]))
        for i, c in sorted(calls.items()):
            print(f"  工具调用 {i}: {c['name']}  参数: {c['args'][:800]}")
    cod = e / (meta.get("response_codex_path") or "response.codex.body.gz")
    if cod.exists():
        evs = sse(cod)
        types = [ev.get("type") for ev in evs]
        print("[Codex 收到的事件]", {t: types.count(t) for t in dict.fromkeys(types)})
        for ev in evs:
            if ev.get("type") in ("response.completed", "response.failed", "response.incomplete", "error"):
                resp = ev.get("response") or ev
                items = [{k: (str(v)[:400]) for k, v in it.items() if k in ("type", "name", "arguments", "content", "status")}
                         for it in (resp.get("output") or [])]
                print("  ", ev.get("type"), "status=", resp.get("status"), "incomplete=", resp.get("incomplete_details"),
                      "error=", resp.get("error"))
                print("   output items:", json.dumps(items, ensure_ascii=False)[:2500])
