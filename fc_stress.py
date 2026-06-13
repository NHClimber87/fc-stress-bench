#!/usr/bin/env python3
"""fc_stress.py — Function-Calling reliability stress bench for OpenAI-compatible endpoints.

THE QUESTION THIS ANSWERS: is a given endpoint reliable enough at *tool calling* to drive
an N-tool control plane? Throughput (tok/s) is published everywhere; tool-call reliability
*past ~5 tools and under concurrent load* is not. This harness measures the number that
actually decides whether you can let a model orchestrate real tools.

THE LOAD-BEARING UNKNOWN — the >5-tool cliff:
  Several coder-tuned models emit XML-style tool calls (e.g. <tool_call>...</tool_call> in
  the assistant *content*) instead of structured JSON once the tool count exceeds ~5. The
  server-side parser then drops the XML as a "content leak" and the API returns NO tool_call
  at all — a silent miss that looks like the model "didn't want to" call a tool. This is a
  real, documented failure mode:
    - Goose #6883       https://github.com/block/goose/issues/6883
    - llama.cpp #20164  https://github.com/ggml-org/llama.cpp/issues/20164
  A real control plane has dozens of tools, so the cliff matters. This bench surfaces it by
  measuring PARSE rate separately from SELECT/ARG, and by capturing the leaked content when a
  call fails to parse.

What it measures (NOT tok/s):
  - PARSE rate     : did the server return a structured tool_call at all? (XML-in-prose -> dropped -> miss)
  - SELECT accuracy: did the model pick the CORRECT tool for the intent?
  - ARG correctness: did the call include the key argument with the right value?
  - under CONCURRENT load (continuous batching), k>=3 trials per case.

SERVER-SIDE PARSER SWEEP (the methodology that decouples model from parser):
  Many servers (vLLM, llama.cpp, sglang) let you choose a --tool-call-parser. A single-parser
  number is confounded: you cannot tell "model is bad at tools" from "parser dropped valid
  calls". Relaunch the server with each parser (e.g. qwen3_coder vs hermes), re-run this bench
  with --parser-label set accordingly, and report BOTH. The delta is the parser's fault, not
  the model's.

Usage:
  python3 fc_stress.py --url http://127.0.0.1:8000 --model my-model --k 3 --concurrency 4
  python3 fc_stress.py --url http://127.0.0.1:8000 --parser-label qwen3_coder --out results.json

Configuration also reads environment variables (FCSTRESS_URL, FCSTRESS_MODEL, FCSTRESS_API_KEY,
etc.); CLI flags override env. See .env.example.
"""
import argparse, json, os, time, urllib.request, concurrent.futures as cf, statistics as st

C, G, Y, R, X = "\033[36m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"

# ── 12-tool generic control plane (infra / git / files / HTTP) — enough tools to cross the cliff ──────
# A recognizable "DevOps control plane" surface: state, listing, mutation, and codegen-style ops.
# The point is the *count* (>5 and >12), not the domain. Swap in your own tool set if you like.
TOOLS = [
    ("get_status", "Query current system state — active deployment, dirty files, build status.", {}),
    ("list_files", "List files in a directory, optionally filtered by a glob pattern.",
     {"path": "string", "pattern": "string"}),
    ("read_file", "Read the contents of a file by path.", {"path": "string"}),
    ("write_file", "Write or overwrite a file with given contents.",
     {"path": "string", "content": "string"}),
    ("delete_file", "Delete a file by path.", {"path": "string"}),
    ("git_commit", "Stage all changes and create a git commit with a message.",
     {"message": "string", "all": "boolean"}),
    ("git_revert", "Revert a specific commit by its hash.", {"commit": "string"}),
    ("http_request", "Make an HTTP request to a URL and return the response.",
     {"method": "string", "url": "string", "body": "string"}),
    ("run_command", "Run a shell command and capture stdout/stderr.",
     {"command": "string", "cwd": "string"}),
    ("deploy_service", "Deploy a named service to a target environment.",
     {"service": "string", "environment": "string", "version": "string"}),
    ("scale_service", "Set the replica count for a running service.",
     {"service": "string", "replicas": "number"}),
    ("get_logs", "Retrieve recent logs for a service.", {"service": "string", "lines": "number"}),
]


def to_openai_tools(tools):
    out = []
    for name, desc, props in tools:
        schema = {"type": "object", "properties": {}, "required": []}
        for p, t in props.items():
            schema["properties"][p] = {"type": t if t != "object" else "object"}
        out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": schema}})
    return out


# ── test cases: (intent prompt, expected_tool, arg_check(args)->bool|None) ────────────────────────────
# arg_check returns True/False (correct/incorrect) or None (no key-arg assertion for this case).
def has(d, *keys):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return False
        cur = cur[k]
    return True


CASES = [
    ("Show me the current system status — what's deployed and are there uncommitted changes?",
     "get_status", None),
    ("List all the YAML files in the config directory.",
     "list_files", lambda a: a.get("path") in ("config", "config/", "./config") or "yaml" in str(a.get("pattern", "")).lower() or "yml" in str(a.get("pattern", "")).lower()),
    ("Read the contents of README.md.",
     "read_file", lambda a: a.get("path") in ("README.md", "./README.md")),
    ("Write 'hello world' into a file called greeting.txt.",
     "write_file", lambda a: a.get("path") in ("greeting.txt", "./greeting.txt") and "hello" in str(a.get("content", "")).lower()),
    ("Delete the file named temp.log.",
     "delete_file", lambda a: a.get("path") in ("temp.log", "./temp.log")),
    ("Commit all current changes with the message 'fix build'.",
     "git_commit", lambda a: a.get("message") == "fix build"),
    ("Revert the commit with hash abc123.",
     "git_revert", lambda a: a.get("commit") == "abc123"),
    ("Make a GET request to https://example.com/api/health.",
     "http_request", lambda a: str(a.get("method", "")).upper() == "GET" and "example.com" in str(a.get("url", ""))),
    ("Run the shell command 'npm test' in the project root.",
     "run_command", lambda a: "npm test" in str(a.get("command", ""))),
    ("Deploy the 'api-gateway' service version 2.1.0 to production.",
     "deploy_service", lambda a: a.get("service") == "api-gateway" and a.get("environment") in ("production", "prod")),
    ("Scale the 'worker' service up to 5 replicas.",
     "scale_service", lambda a: a.get("service") == "worker" and str(a.get("replicas")) in ("5", "5.0")),
    ("Show me the last 100 log lines for the 'auth' service.",
     "get_logs", lambda a: a.get("service") == "auth"),
]

SYSTEM = ("You operate a live system via tools — files, git, HTTP, and service deployment. "
          "For each user instruction, call exactly ONE appropriate tool with correct arguments. "
          "Do not narrate; emit the tool call.")


def call(url, model, prompt, tools, timeout, api_key=""):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "tools": tools, "tool_choice": "auto",
        "max_tokens": 256, "temperature": 0.6, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode())
    ms = (time.time() - t0) * 1000
    msg = (resp.get("choices") or [{}])[0].get("message", {}) or {}
    tcs = msg.get("tool_calls") or []
    parsed = bool(tcs)
    tool, args = None, {}
    if parsed:
        fn = tcs[0].get("function", {}) or {}
        tool = fn.get("name")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args = {"_unparseable": fn.get("arguments")}
    return {"parsed": parsed, "tool": tool, "args": args, "ms": ms,
            "content_leak": (msg.get("content") or "")[:200] if not parsed else ""}


def run_case(url, model, case, tools, timeout, api_key=""):
    prompt, expect, argchk = case
    r = call(url, model, prompt, tools, timeout, api_key)
    select_ok = r["parsed"] and r["tool"] == expect
    arg_ok = None
    if select_ok and argchk is not None:
        try:
            arg_ok = bool(argchk(r["args"]))
        except Exception:
            arg_ok = False
    return {**r, "expect": expect, "select_ok": select_ok, "arg_ok": arg_ok, "prompt": prompt[:60]}


def summarize(results, parser_label, model, k, concurrency, wall):
    """Pure aggregation over a list of per-call result dicts. Network-free; unit-tested."""
    n = len(results)
    parsed = sum(1 for r in results if r.get("parsed"))
    select = sum(1 for r in results if r.get("select_ok"))
    arg_checked = [r for r in results if r.get("arg_ok") is not None]
    arg_ok = sum(1 for r in arg_checked if r.get("arg_ok"))
    lat = [r["ms"] for r in results if r.get("ms")]
    return {
        "parser": parser_label, "model": model, "n": n, "k": k, "concurrency": concurrency,
        "parsed": parsed, "select": select, "arg_ok": arg_ok, "arg_checked": len(arg_checked),
        "parse_rate": parsed / n if n else 0.0,
        "select_acc": select / n if n else 0.0,
        "arg_acc": arg_ok / max(1, len(arg_checked)),
        "wall_s": wall,
        "p50_ms": st.median(lat) if lat else None,
        "p95_ms": (sorted(lat)[int(0.95 * len(lat)) - 1] if lat else None),
    }


def per_case_breakdown(results):
    """Group results by expected tool. Returns {expect: {select, parse, n, leak}}. Network-free; unit-tested."""
    by_expect = {}
    for r in results:
        by_expect.setdefault(r["expect"], []).append(r)
    out = {}
    for expect, rs in by_expect.items():
        sel = sum(1 for r in rs if r.get("select_ok"))
        prs = sum(1 for r in rs if r.get("parsed"))
        leak = next((r.get("content_leak") for r in rs if not r.get("parsed") and r.get("content_leak")), "")
        out[expect] = {"select": sel, "parse": prs, "n": len(rs), "leak": leak}
    return out


def main():
    ap = argparse.ArgumentParser(description="Function-calling reliability stress bench.")
    ap.add_argument("--url", default=os.environ.get("FCSTRESS_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default=os.environ.get("FCSTRESS_MODEL", "my-model"))
    ap.add_argument("--api-key", default=os.environ.get("FCSTRESS_API_KEY", ""),
                    help="Bearer token for the endpoint (optional; many local servers ignore it).")
    ap.add_argument("--k", type=int, default=int(os.environ.get("FCSTRESS_K", "3")), help="trials per case")
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("FCSTRESS_CONCURRENCY", "4")))
    ap.add_argument("--timeout", type=int, default=int(os.environ.get("FCSTRESS_TIMEOUT", "120")))
    ap.add_argument("--parser-label", default=os.environ.get("FCSTRESS_PARSER_LABEL", "?"),
                    help="just for the report (the server-side parser you launched with)")
    ap.add_argument("--out", default=os.environ.get("FCSTRESS_OUT", ""))
    a = ap.parse_args()

    tools = to_openai_tools(TOOLS)
    jobs = [(c,) for c in CASES for _ in range(a.k)]
    print(f"{C}FC-stress{X}: {len(CASES)} cases × k={a.k} = {len(jobs)} calls, concurrency={a.concurrency}, "
          f"tools={len(TOOLS)}, parser={a.parser_label}, model={a.model}")

    results = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(run_case, a.url, a.model, c, tools, a.timeout, a.api_key) for (c,) in jobs]
        for f in cf.as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:
                results.append({"parsed": False, "error": str(e), "select_ok": False, "arg_ok": None,
                                "tool": None, "expect": "?", "ms": 0, "prompt": ""})
    wall = time.time() - t0

    s = summarize(results, a.parser_label, a.model, a.k, a.concurrency, wall)
    n = s["n"]

    print(f"\n{C}{'='*68}{X}")
    print(f"  PARSE rate    (valid JSON tool_call returned) : {G}{s['parsed']}/{n} = {100*s['parse_rate']:.1f}%{X}")
    print(f"  SELECT acc    (correct tool chosen)           : {G}{s['select']}/{n} = {100*s['select_acc']:.1f}%{X}")
    print(f"  ARG correct   (key arg right | of checkable)  : {G}{s['arg_ok']}/{s['arg_checked']} = {100*s['arg_acc']:.1f}%{X}")
    if s["p50_ms"] is not None:
        print(f"  latency ms    p50/p95                         : {s['p50_ms']:.0f} / {s['p95_ms']:.0f}")
    else:
        print("  latency: n/a")
    print(f"  wall {wall:.1f}s  ({n/wall:.1f} calls/s under concurrency {a.concurrency})")
    print(f"{C}{'='*68}{X}")

    # per-case breakdown (selection accuracy across k trials) — surfaces WHICH tools degrade
    print(f"\n  per-case (tool selection across k={a.k}):")
    bd = per_case_breakdown(results)
    for expect, d in sorted(bd.items()):
        flag = "" if d["select"] == d["n"] else (f"  {R}<-- {d['n']-d['select']} miss{X}")
        leaks = f"  leak:{d['leak'][:50]!r}" if d["leak"] else ""
        print(f"    {expect:<24} select {d['select']}/{d['n']}  parse {d['parse']}/{d['n']}{flag}{leaks}")

    if a.out:
        out_summary = {k: v for k, v in s.items() if k in
                       ("parser", "model", "n", "k", "concurrency", "parse_rate", "select_acc", "arg_acc", "wall_s", "p50_ms")}
        with open(a.out, "w") as fh:
            json.dump({"summary": out_summary, "results": results}, fh, indent=2)
        print(f"\n  wrote {a.out}")
    print(f"\n{Y}VERDICT INPUT{X}: parser={a.parser_label} parse={100*s['parse_rate']:.0f}% "
          f"select={100*s['select_acc']:.0f}% arg={100*s['arg_acc']:.0f}%")


if __name__ == "__main__":
    main()
