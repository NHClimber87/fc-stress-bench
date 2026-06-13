"""Network-free unit tests for the pure functions in fc_stress.

These exercise the scoring/aggregation logic with synthetic result dicts, so they
run without any endpoint. Run with: python3 -m pytest -q  (or plain `python3 tests/test_fc_stress.py`).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fc_stress as fc


def test_to_openai_tools_shape():
    tools = fc.to_openai_tools(fc.TOOLS)
    assert len(tools) == len(fc.TOOLS) == 12
    first = tools[0]
    assert first["type"] == "function"
    assert first["function"]["name"] == "get_status"
    assert first["function"]["parameters"]["type"] == "object"
    # a tool with params carries them through
    by_name = {t["function"]["name"]: t for t in tools}
    deploy = by_name["deploy_service"]
    props = deploy["function"]["parameters"]["properties"]
    assert set(props) == {"service", "environment", "version"}
    assert props["version"]["type"] == "string"


def test_has_nested_lookup():
    assert fc.has({"a": {"b": 1}}, "a", "b") is True
    assert fc.has({"a": {"b": 1}}, "a", "c") is False
    assert fc.has({"a": 1}, "a", "b") is False  # a is not a dict
    assert fc.has({}, "x") is False
    assert fc.has({"x": 0}, "x") is True


def test_cases_arg_checks_pass_on_correct_args():
    """Every case's arg_check (when present) should accept a hand-built correct arg dict."""
    correct = {
        "get_status": {},
        "list_files": {"path": "config", "pattern": "*.yaml"},
        "read_file": {"path": "README.md"},
        "write_file": {"path": "greeting.txt", "content": "hello world"},
        "delete_file": {"path": "temp.log"},
        "git_commit": {"message": "fix build", "all": True},
        "git_revert": {"commit": "abc123"},
        "http_request": {"method": "GET", "url": "https://example.com/api/health"},
        "run_command": {"command": "npm test", "cwd": "."},
        "deploy_service": {"service": "api-gateway", "environment": "production", "version": "2.1.0"},
        "scale_service": {"service": "worker", "replicas": 5},
        "get_logs": {"service": "auth", "lines": 100},
    }
    for prompt, expect, argchk in fc.CASES:
        if argchk is None:
            continue
        assert argchk(correct[expect]) is True, f"arg_check for {expect} rejected correct args"


def test_cases_arg_checks_reject_wrong_args():
    """A wrong arg dict should be rejected by checks that assert a specific value."""
    wrong = {
        "git_commit": {"message": "totally wrong message"},
        "git_revert": {"commit": "deadbeef"},
        "deploy_service": {"service": "api-gateway", "environment": "staging"},
        "scale_service": {"service": "worker", "replicas": 99},
        "get_logs": {"service": "billing"},
    }
    checks = {expect: argchk for _, expect, argchk in fc.CASES}
    for name, args in wrong.items():
        assert checks[name](args) is False, f"arg_check for {name} accepted wrong args"


def _mk(expect, parsed=True, tool=None, select_ok=None, arg_ok=None, ms=10.0, leak=""):
    tool = expect if tool is None else tool
    if select_ok is None:
        select_ok = parsed and tool == expect
    return {"expect": expect, "parsed": parsed, "tool": tool, "select_ok": select_ok,
            "arg_ok": arg_ok, "ms": ms, "content_leak": leak}


def test_summarize_all_correct():
    results = [_mk("get_status", arg_ok=None), _mk("git_commit", arg_ok=True),
               _mk("git_revert", arg_ok=True)]
    s = fc.summarize(results, "hermes", "m", k=1, concurrency=1, wall=1.0)
    assert s["n"] == 3
    assert s["parse_rate"] == 1.0
    assert s["select_acc"] == 1.0
    assert s["arg_acc"] == 1.0  # 2/2 checkable
    assert s["arg_checked"] == 2
    assert s["p50_ms"] == 10.0
    assert s["parser"] == "hermes"


def test_summarize_parse_drop_distinct_from_select():
    # A call that failed to PARSE (XML-in-prose leak) is a parse miss AND a select miss,
    # but it is NOT counted against ARG accuracy (arg_ok stays None).
    results = [
        _mk("deploy_service", arg_ok=True),
        _mk("get_logs", parsed=False, tool=None, select_ok=False, arg_ok=None,
            leak="<tool_call>{...}</tool_call>"),
    ]
    s = fc.summarize(results, "qwen3_coder", "m", k=1, concurrency=1, wall=2.0)
    assert s["parse_rate"] == 0.5
    assert s["select_acc"] == 0.5
    assert s["arg_acc"] == 1.0  # only the 1 checkable arg, which was right
    assert s["arg_checked"] == 1


def test_summarize_empty():
    s = fc.summarize([], "?", "m", k=0, concurrency=1, wall=0.0)
    assert s["n"] == 0
    assert s["parse_rate"] == 0.0
    assert s["select_acc"] == 0.0
    assert s["arg_acc"] == 0.0  # max(1, 0) guard prevents ZeroDivision
    assert s["p50_ms"] is None


def test_per_case_breakdown_groups_and_flags_leak():
    results = [
        _mk("deploy_service"),
        _mk("deploy_service"),
        _mk("get_logs", parsed=False, tool=None, select_ok=False, leak="<tool_call>leaked</tool_call>"),
        _mk("get_logs"),
    ]
    bd = fc.per_case_breakdown(results)
    assert bd["deploy_service"]["select"] == 2
    assert bd["deploy_service"]["parse"] == 2
    assert bd["deploy_service"]["n"] == 2
    assert bd["deploy_service"]["leak"] == ""
    assert bd["get_logs"]["select"] == 1
    assert bd["get_logs"]["parse"] == 1
    assert bd["get_logs"]["n"] == 2
    assert "leaked" in bd["get_logs"]["leak"]


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
