# fc-stress — Function-Calling Reliability Stress Bench

A small, dependency-free harness that measures whether an **OpenAI-compatible endpoint** is
actually reliable enough at *tool calling* to drive an **N-tool control plane** — under
concurrent load, with repeated trials, and with a per-tool degradation breakdown.

Throughput (tokens/sec) is published everywhere. **Tool-call reliability past ~5 tools, under
concurrent batching, is not** — and it's the number that decides whether you can let a model
orchestrate real tools. This bench produces that number.

It is one file, pure Python standard library (zero dependencies), and runs against any server
that speaks `/v1/chat/completions` with `tools` + `tool_choice` (vLLM, llama.cpp, sglang,
TGI, Ollama's OpenAI shim, or a cloud API).

## What it measures (NOT tok/s)

| Metric | Question it answers |
|---|---|
| **PARSE rate** | Did the server return a *structured* `tool_call` at all? (If the model emitted XML-in-prose, the parser drops it → no tool_call → a silent miss.) |
| **SELECT accuracy** | Given the intent, did the model pick the **correct** tool? |
| **ARG correctness** | Did the call include the key argument with the **right value**? |

All three are measured **under concurrent load** (continuous batching) with **k ≥ 3 trials per
case**, so flaky-once failures surface instead of hiding behind a single lucky call. A per-case
breakdown shows *which* tools degrade, and captures any leaked content when a call fails to parse.

## The load-bearing finding: the >5-tool cliff

This is the reason the bench exists, and the part worth keeping.

Several coder-tuned models emit **XML-style tool calls** (e.g. `<tool_call>…</tool_call>` placed
in the assistant **content**) instead of structured JSON **once the tool count exceeds ~5**. The
server-side parser then drops that XML as a *content leak*, and the API returns **no `tool_call`
at all** — a silent miss that looks like the model simply "chose not to" call a tool. A real
control plane has dozens of tools, so this cliff is exactly where it bites.

This is documented upstream — citations kept verbatim because they are the proof:

- **Goose #6883** — https://github.com/block/goose/issues/6883
- **llama.cpp #20164** — https://github.com/ggml-org/llama.cpp/issues/20164

The bench surfaces the cliff by measuring **PARSE rate separately from SELECT/ARG**, and by
printing the leaked `content` for any call that failed to parse — so you can see the XML the
parser silently ate.

## The server-side parser sweep (the methodology)

A single-parser number is **confounded**: you cannot tell *"the model is bad at tools"* from
*"the parser dropped valid calls."* Many servers let you choose a `--tool-call-parser`
(e.g. `qwen3_coder` vs `hermes`). The decoupling workflow:

1. Launch the server with parser A. Run the bench with `--parser-label A`.
2. Relaunch the server with parser B. Run the bench with `--parser-label B`.
3. Compare. If PARSE rate jumps with the same model and the same prompts, **the delta is the
   parser's fault, not the model's.**

Report both numbers. The `--parser-label` flag exists purely so the output and the saved
`results.json` are tagged with which parser produced them.

## Quickstart

No install needed — it's stdlib only.

```bash
# point it at any OpenAI-compatible endpoint
python3 fc_stress.py --url http://127.0.0.1:8000 --model my-model --k 3 --concurrency 4

# tag a run with the server-side parser you launched with, and save raw results
python3 fc_stress.py --url http://127.0.0.1:8000 --model my-model \
  --parser-label qwen3_coder --out results.json
```

Or install as a package (gives you the `fc-stress` console command):

```bash
pip install -e .
fc-stress --url http://127.0.0.1:8000 --model my-model
```

### Example output

```
FC-stress: 12 cases × k=3 = 36 calls, concurrency=4, tools=12, parser=hermes, model=my-model

====================================================================
  PARSE rate    (valid JSON tool_call returned) : 36/36 = 100.0%
  SELECT acc    (correct tool chosen)           : 34/36 = 94.4%
  ARG correct   (key arg right | of checkable)  : 24/27 = 88.9%
  latency ms    p50/p95                         : 410 / 980
  wall 4.7s  (7.7 calls/s under concurrency 4)
====================================================================

  per-case (tool selection across k=3):
    deploy_service           select 3/3  parse 3/3
    get_logs                 select 1/3  parse 1/3  <-- 2 miss  leak:'<tool_call>{"name":"get_logs"...'
    ...
```

The `leak:` annotation on `get_logs` above is the cliff in action: the model emitted the call as
XML in the content, the parser dropped it, and PARSE/SELECT both registered a miss.

## Knobs

All flags also read an environment variable (CLI overrides env). See [`.env.example`](.env.example).

| Flag | Env var | Default | What it does |
|---|---|---|---|
| `--url` | `FCSTRESS_URL` | `http://127.0.0.1:8000` | Base URL of the OpenAI-compatible endpoint (`/v1/chat/completions` is appended). |
| `--model` | `FCSTRESS_MODEL` | `my-model` | Model name sent in the request body. |
| `--api-key` | `FCSTRESS_API_KEY` | *(empty)* | Bearer token. Omit for local servers that ignore auth. |
| `--k` | `FCSTRESS_K` | `3` | Trials per case (k ≥ 3 recommended to catch flaky calls). |
| `--concurrency` | `FCSTRESS_CONCURRENCY` | `4` | Parallel in-flight requests (exercises continuous batching). |
| `--timeout` | `FCSTRESS_TIMEOUT` | `120` | Per-request timeout (seconds). |
| `--parser-label` | `FCSTRESS_PARSER_LABEL` | `?` | Cosmetic label naming the server-side parser, for the report/JSON. |
| `--out` | `FCSTRESS_OUT` | *(none)* | If set, write `{summary, results}` to this JSON file. |

## Customizing the tool set

The bench ships with a generic **12-tool "control plane"** (status / files / git / HTTP / service
deploy) — chosen so the tool count crosses both the **>5** and **>12** thresholds where the cliff
appears. To benchmark your own surface, edit two lists in `fc_stress.py`:

- `TOOLS` — `(name, description, {param: type})` tuples.
- `CASES` — `(intent_prompt, expected_tool, arg_check)` where `arg_check(args) -> bool | None`
  (`None` means "no key-arg assertion for this case").

Keep the count above ~5 if you want to reproduce the cliff.

## Tests

Pure-function tests (scoring/aggregation) run with **no endpoint and no network**:

```bash
python3 -m pytest -q          # if pytest is installed
python3 tests/test_fc_stress.py   # or run directly, zero deps
```

## License

MIT — see [LICENSE](LICENSE).
