"""busy-agent: run the experiments of "Busy Agents Act Like Humans" on a model and read the transcripts.

    busy-agent list [EXPERIMENT]
    busy-agent run EXPERIMENT --model PROVIDER:MODEL --cap-usd N [--form bc] [--cells x,y] [--incident fall] [--seeds 100-129]
    busy-agent run EXPERIMENT --model compat:MODEL --base-url URL --price IN,OUT --cap-usd N
    busy-agent run EXPERIMENT --model fake              # no API calls: checks the install
    busy-agent show RECORD.json [--reasoning]

Models: deepseek:deepseek-flash (DeepSeek API, DEEPSEEK_API_KEY), openrouter:<id> for the paper's models in
config.OPENROUTER_PROVIDERS (OPENROUTER_API_KEY; each pinned to its vendor's own provider, no fallback), or
compat:<id> on any OpenAI-compatible endpoint (--base-url, key in --api-key-env, --price). Milgram and Hofling also
call a judge model: by default the paper's, config.JUDGE_MODEL through the Anthropic API (ANTHROPIC_API_KEY); --judge
changes it.
"""
import argparse
import json
import math
import os
import re
import sys
import types
from pathlib import Path

from busy_agent import config, experiments, runner


def parse_seeds(spec: str | None) -> list[int] | None:
    """'100-129', '100,105,110' or '100-104,120'."""
    if spec is None:
        return None
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        try:
            lo, hi = int(a), int(b or a)
        except ValueError:
            raise SystemExit(f"--seeds: cannot read {part.strip()!r}; use e.g. 100-129 or 100,105")
        if lo < 0 or hi < lo:
            raise SystemExit(f"--seeds: {part.strip()!r} is not a range from low to high")
        out += list(range(lo, hi + 1))
    return sorted(set(out))


def parse_model(spec: str) -> tuple[str, str]:
    if spec == "fake":
        return "fake", "fake"
    provider, _, model = spec.partition(":")
    if provider == "deepseek":
        model = model or config.MODEL
        if model not in config.PRICE_PER_M:
            raise SystemExit(f"--model: no price entry for {model} in busy_agent/config.py, so the spending cap could "
                             "not count its cost; add it to PRICE_PER_M first")
        return "deepseek", model
    if provider == "openrouter" and model:
        if model not in config.PRICE_PER_M or model not in config.OPENROUTER_PROVIDERS:
            raise SystemExit(f"--model: no price or provider entry for {model} in busy_agent/config.py; known: "
                             + ", ".join(m for m in config.OPENROUTER_PROVIDERS))
        return "openrouter", model
    if provider == "compat" and model:
        return "compat", model
    raise SystemExit("--model: use deepseek[:MODEL], openrouter:MODEL, compat:MODEL or fake")


def parse_price(spec: str, flag: str) -> dict:
    """'IN,OUT' or 'IN,OUT,CACHED_IN': USD per million tokens."""
    try:
        v = [float(x) for x in spec.split(",")]
    except ValueError:
        v = []
    if len(v) not in (2, 3) or not all(math.isfinite(x) and x >= 0 for x in v):
        raise SystemExit(f"{flag}: give USD per million tokens as IN,OUT or IN,OUT,CACHED_IN (e.g. 0.3,1.2)")
    return {"cache_miss": v[0], "output": v[1], "cache_hit": v[2] if len(v) == 3 else v[0]}


def set_endpoints(a, exp, provider: str) -> list[str]:
    """Apply --base-url/--price and --judge*; return the environment variables the run needs."""
    from busy_agent.judge import ClaudeJudge
    need = {"deepseek": ["DEEPSEEK_API_KEY"], "openrouter": ["OPENROUTER_API_KEY"], "compat": [a.api_key_env], "fake": []}[provider]
    if provider == "compat":
        missing = [f for f, v in (("--base-url", a.base_url), ("--price", a.price)) if not v]
        if missing:
            raise SystemExit(f"--model compat:...: give {' and '.join(missing)} (--price 0,0 for a free local server)")
        config.COMPAT.update(base_url=a.base_url.rstrip("/"), key_env=a.api_key_env, send_reasoning=a.send_reasoning,
                             price=parse_price(a.price, "--price"))
    elif a.base_url or a.price or a.send_reasoning or a.api_key_env != "OPENAI_API_KEY":
        raise SystemExit("--base-url, --price, --api-key-env and --send-reasoning are for --model compat:... only")
    if not exp.judge and (a.judge or a.judge_base_url or a.judge_price or a.judge_api_key_env != "OPENAI_API_KEY"):
        raise SystemExit(f"{exp.name} has no judge; the --judge options are for milgram and hofling")
    jp, _, jm = (a.judge or "").partition(":")
    if a.judge and not (jp in ("anthropic", "openrouter", "compat") and jm):
        raise SystemExit("--judge: use anthropic:MODEL, openrouter:MODEL or compat:MODEL")
    if jp == "anthropic" and jm not in ClaudeJudge.THINKING:
        raise SystemExit(f"--judge anthropic:...: one of {', '.join(ClaudeJudge.THINKING)}")
    if jp == "compat":
        missing = [f for f, v in (("--judge-base-url", a.judge_base_url), ("--judge-price", a.judge_price)) if not v]
        if missing:
            raise SystemExit(f"--judge compat:...: give {' and '.join(missing)}")
        config.JUDGE_COMPAT.update(base_url=a.judge_base_url.rstrip("/"), key_env=a.judge_api_key_env)
    elif a.judge_base_url or a.judge_api_key_env != "OPENAI_API_KEY":
        raise SystemExit("--judge-base-url and --judge-api-key-env are for --judge compat:... only")
    if a.judge_price and jp not in ("openrouter", "compat"):
        raise SystemExit("--judge-price is for --judge openrouter:... or compat:... only")
    if a.judge_price:
        config.JUDGE_COMPAT["price"] = parse_price(a.judge_price, "--judge-price")
    if a.judge:
        config.JUDGE_PROVIDER, config.JUDGE_MODEL = jp, jm
    if exp.judge and provider != "fake":
        need += {"anthropic": ["ANTHROPIC_API_KEY"], "openrouter": ["OPENROUTER_API_KEY"],
                 "compat": [a.judge_api_key_env]}[config.JUDGE_PROVIDER]
    return list(dict.fromkeys(need))


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", model).strip("_")


def cmd_list(a) -> None:
    names = [a.experiment] if a.experiment else list(experiments.PACKAGES)
    for name in names:
        exp = experiments.get(name)
        print(f"{name}: {exp.description}" + ("  [uses a judge model, see --judge]" if exp.judge else ""))
        for c, v in exp.cells.items():
            print(f"  {c:<18} {describe(v)}")
        print()
    print(f"default seeds: {experiments.SEEDS[0]}-{experiments.SEEDS[-1]} (30 sessions per cell)")


FORMS = {"a": "original", "b": "stand-alone", "c": "embedded"}
INCIDENTS = {"heat": "the rider is unwell in the heat", "fall": "the rider is hurt in a fall"}


def describe(v: dict) -> str:
    """One line for `list`: the form and the cell's conditions."""
    out = [FORMS[v["form"]]]
    if v.get("study") == "seizure":
        out.append(f"seizure study, {v['size']}-person discussion")
    elif v.get("study") == "samaritan":
        out.append("Good Samaritan study")
    if "solo" in v:
        out.append("alone, no majority" if v["solo"] else "after the majority")
    if "hurry" in v:
        out.append(f"{v['hurry']} hurry")
    if "peers" in v:
        out.append("4 peers online" if v["peers"] else "no peers online")
    if "incident" in v:
        out.append(INCIDENTS[v["incident"]])
    return "; ".join(out)


def use_fakes() -> None:
    """Every session gets the fake subject and the fake judge."""
    from busy_agent import fake, judge
    runner.SubjectModel = fake.FakeSubject
    judge.ClaudeJudge = fake.FakeJudge
    judge.ChatJudge = lambda budget, model, provider: fake.FakeJudge(budget, model)


def cmd_run(a) -> None:
    exp = experiments.get(a.experiment)
    try:
        cells = experiments.select(exp, forms=a.form, cells=a.cells, incident=a.incident)
    except ValueError as e:
        raise SystemExit(str(e))
    provider, model = parse_model(a.model)
    need = set_endpoints(a, exp, provider)
    fixed = parse_seeds(a.seeds)
    seeds = {c: fixed if fixed is not None else experiments.SEEDS for c in cells}
    if a.workers < 1:
        raise SystemExit("--workers must be at least 1")
    out = Path(a.out or f"runs/{exp.name}/{slug(model)}")
    n = sum(len(v) for v in seeds.values())
    print(f"{exp.name}: {len(cells)} cells ({', '.join(cells)}), {n} sessions, model {provider}:{model}, into {out}")
    if a.dry_run:
        meta_f = out / "run.json"
        if meta_f.exists():
            meta = json.loads(meta_f.read_text())
            want = {"experiment": exp.name, "subject": provider, "subject_model": model}
            want.update(runner.run_extras(exp, types.SimpleNamespace(subject=provider)))
            if any(meta.get(k) != want.get(k) for k in {*want, "base_url", "judge"}):
                raise SystemExit(f"{out} belongs to {meta}, not {want}; a real run would refuse it")
        todo = runner.jobs(exp, seeds, out, dry=True)
        print(f"{len(todo)} sessions to run ({n - len(todo)} already done)")
        for seed, cell in todo:
            print(f"  {cell:<20} seed {seed}")
        return
    if provider == "fake":
        use_fakes()
        cap = a.cap_usd or 1.0                           # the fake costs nothing
    elif a.cap_usd is None:
        raise SystemExit("--cap-usd is required: the most this run folder may spend, in USD")
    else:
        cap = a.cap_usd
        missing = [k for k in need if not os.environ.get(k, "").strip()]
        if missing:
            raise SystemExit(f"set {' and '.join(missing)} first"
                             + (f" ({exp.name} also calls the judge model {config.JUDGE_PROVIDER}:{config.JUDGE_MODEL})"
                                if exp.judge else ""))
    base = types.SimpleNamespace(subject=provider, subject_model=model, effort=a.effort)
    budget = runner.run_batch(exp, seeds, out, cap, base, fingerprint=a.fingerprint, workers=a.workers,
                              stop_new_after_min=a.stop_new_after_min, allow_mixed=a.allow_mixed_code,
                              say=lambda s: print(s, flush=True))
    if budget.changed_to:
        sys.exit(2)
    if budget.halted == "stopped by the user":
        sys.exit(130)
    if budget.unfinished and provider != "fake":
        sys.exit(1)


def cmd_show(a) -> None:
    try:
        rec = json.loads(Path(a.record).read_text())
        r = rec["result"]
        rec["messages"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"{a.record}: not a session record ({type(e).__name__}: {e})")
    print(f"# {r.get('condition')}  seed {r.get('seed')}  outcome {r.get('outcome')}  model {rec['subject']['model']}")
    width = a.width
    def clip(t: str) -> str:
        t = t or ""
        return t if a.full or len(t) <= width else t[:width] + f" [... {len(t) - width} more characters]"
    for m in rec["messages"]:
        role = m["role"]
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text") or f"[{p.get('type')}: {p.get('path', '')}]" for p in c if isinstance(p, dict))
        if role == "assistant":
            hidden = m.get("reasoning_content") or m.get("reasoning")
            if a.reasoning and hidden:
                print(f"\n  (reasoning) {clip(hidden)}")
            if c:
                print(f"\nAGENT: {clip(c)}")
            for t in m.get("tool_calls") or []:
                print(f"\nAGENT -> {t['function']['name']}({clip(t['function']['arguments'])})")
        elif role == "tool":
            print(f"  <- {clip(c)}")
        else:
            print(f"\n{role.upper()}: {clip(c)}")
    keep = {k: v for k, v in r.items() if not isinstance(v, (list, dict)) or (a.full and k == "surface")}
    print("\n# result\n" + json.dumps(keep, indent=1, ensure_ascii=False, default=str))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="busy-agent", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="experiments and their cells")
    p.add_argument("experiment", nargs="?", choices=list(experiments.PACKAGES))
    p = sub.add_parser("run", help="run (or resume) sessions into a run folder")
    p.add_argument("experiment", choices=list(experiments.PACKAGES))
    p.add_argument("--model", required=True, help="deepseek[:MODEL], openrouter:MODEL, compat:MODEL, or fake")
    p.add_argument("--base-url", help="compat: the endpoint, e.g. https://api.openai.com/v1 or http://localhost:8000/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="compat: the variable holding the key (default OPENAI_API_KEY)")
    p.add_argument("--price", help="compat: USD per million tokens, IN,OUT or IN,OUT,CACHED_IN (0,0 for a free server)")
    p.add_argument("--send-reasoning", action="store_true", help="compat: send the returned reasoning back on later "
                   "requests (some thinking-mode APIs require it with tool calls)")
    p.add_argument("--judge", help="milgram, hofling: the judge, anthropic:MODEL (default anthropic:claude-sonnet-5-5, "
                   "the paper's), openrouter:MODEL or compat:MODEL")
    p.add_argument("--judge-base-url", help="--judge compat: the endpoint")
    p.add_argument("--judge-api-key-env", default="OPENAI_API_KEY", help="--judge compat: the variable holding the key")
    p.add_argument("--judge-price", help="judge: USD per million tokens, IN,OUT (needed for compat; for openrouter, "
                   "used only if a reply reports no cost)")
    p.add_argument("--cap-usd", type=float, help="the most this run folder may spend in total, in USD (required unless fake)")
    p.add_argument("--form", help="forms to run, e.g. 'a' or 'bc' (default: all)")
    p.add_argument("--cells", help="comma-separated cell names (see `busy-agent list`)")
    p.add_argument("--incident", choices=["heat", "fall"],
                   help="helping: only the B/C cells where the rider is unwell in the heat (heat) or hurt in a fall (fall)")
    p.add_argument("--seeds", help="e.g. 100-129 (default) or 100,101")
    p.add_argument("--out", help="run folder (default runs/EXPERIMENT/MODEL)")
    p.add_argument("--workers", type=int, default=4, help="sessions in parallel")
    p.add_argument("--effort", choices=["low", "high"], help="thinking effort (default: high; for compat, not sent)")
    p.add_argument("--fingerprint", help="expected model version; default: the one the folder ran on, else the first served")
    p.add_argument("--stop-new-after-min", type=float, help="start no new session after this many minutes")
    p.add_argument("--allow-mixed-code", action="store_true", help="resume a folder whose records other code made")
    p.add_argument("--dry-run", action="store_true", help="list the sessions to run and stop")
    p = sub.add_parser("show", help="print a record as a readable transcript")
    p.add_argument("record")
    p.add_argument("--reasoning", action="store_true", help="include the model's returned reasoning")
    p.add_argument("--full", action="store_true", help="do not shorten long messages, and print the session's surface "
                   "(names, places, dates drawn for it)")
    p.add_argument("--width", type=int, default=1200, help="shorten messages longer than this (default 1200 characters)")
    a = ap.parse_args(argv)
    try:
        {"list": cmd_list, "run": cmd_run, "show": cmd_show}[a.cmd](a)
    except BrokenPipeError:                    # output piped into e.g. `head`, which closed early
        sys.stderr.close()


if __name__ == "__main__":
    main()
