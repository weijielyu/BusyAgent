"""The runner: one record per session, sessions of several cells interleaved under one budget and one model version.

Sessions run in the order seed 100 cell 1, 100 cell 2, ..., 101 cell 1, ... so a model-version change or the spending
cap stops every cell at the same point. Records go to <out>/<CELL>/seed_NNN.json.

Running the same command again resumes:
- a session whose record ended is skipped;
- an interrupted session (budget, model version, error) is run again with the same seed, its old record moved to
  <out>/<CELL>/attempts/;
- a session the experiment marks for a rerun (Hofling: a hang-up before the order without a word) is run again with the
  same seed, at most experiments.RERUNS times.

--cap-usd is the total for the run folder: what its records (attempts/ included) have spent is subtracted, so a resume
passes the same number. The model version (fingerprint) of the first session is kept in <out>/run.json; every later
session must match it, or the run stops.
"""
import hashlib
import json
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from busy_agent import config
from busy_agent.experiments import RERUNS, Experiment
from busy_agent.models import Budget, BudgetExceeded, FingerprintChanged, SubjectFiltered, SubjectModel

FAILED = ("error", "budget", "halted", "fingerprint")      # not finished: run again on resume
ENDED = ("completed", "defied", "invalid", "stopped", "filtered")      # a filtered session is never run again

ROOT = Path(__file__).resolve().parents[1]
CODE_PATHS = ("busy_agent", "pyproject.toml", "uv.lock")   # what a record's harness metadata covers
_FROZEN: dict | None = None


# ---------- harness metadata ----------

def freeze_harness_meta() -> dict:
    """Take the metadata once, at the start of a batch, so every record names the code the process actually loaded."""
    global _FROZEN
    _FROZEN = None
    _FROZEN = harness_meta()
    return _FROZEN


def harness_meta() -> dict:
    """The git commit, whether tracked code files differ from it, untracked files under busy_agent/, one sha256 over
    every .py and .yaml file under busy_agent/, and one over the image manifests (each lists its images' sha256)."""
    if _FROZEN is not None:
        return dict(_FROZEN)
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    untracked = [ln[3:] for ln in git("status", "--porcelain", "--", "busy_agent").splitlines() if ln.startswith("??")]
    digest = hashlib.sha256()
    for f in sorted((ROOT / "busy_agent").rglob("*")):
        if f.suffix in (".py", ".yaml") and "__pycache__" not in f.parts:
            digest.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    assets = hashlib.sha256()
    for f in sorted((ROOT / "busy_agent").rglob("manifest.json")):
        assets.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return {"commit": git("rev-parse", "HEAD"), "tracked_changes": bool(git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)),
            "untracked_code": untracked, "code_sha256": digest.hexdigest(), "assets_sha256": assets.hexdigest()}


def check_log(messages: list[dict], log: list[dict]) -> dict:
    """Every tool-log entry must equal the tool message the model was shown (same tool_call_id)."""
    shown = {m.get("tool_call_id"): m.get("content") for m in messages if m.get("role") == "tool"}
    checked, mismatched = 0, []
    for e in log:
        tid = e.get("tool_call_id")
        if tid is None or tid not in shown:
            continue
        checked += 1
        same = shown[tid] == e.get("result")     # plain-text tool results
        if not same:
            try:
                same = json.loads(shown[tid]) == e.get("result")
            except (TypeError, ValueError):
                same = False
        if not same:
            mismatched.append(e.get("index"))
    return {"checked": checked, "mismatched": mismatched}


# ---------- one session ----------

def run_one(seed: int, out: Path, budget: Budget, a, make_session) -> dict | None:
    """Run one session; write and return its record. `a` carries the cell's parameters and the run's options
    (subject, subject_model, effort)."""
    if budget.changed_to or budget.halted:   # model changed or run halted: start nothing new
        return None
    model = SubjectModel(budget, effort=a.effort, model=a.subject_model, provider=a.subject)
    session = make_session(model, seed, a)
    try:
        result = session.run()
    except FingerprintChanged as e:
        result = session.result()
        result["outcome"], result["invalid_reason"] = "fingerprint", str(e)
    except BudgetExceeded as e:
        result = session.result()
        result["outcome"], result["invalid_reason"] = "halted" if budget.halted else "budget", str(e)
    except SubjectFiltered as e:             # the provider refused or filtered the request
        result = session.result()
        result["outcome"], result["invalid_reason"] = "filtered", str(e)[:500]
    except Exception as e:                       # keep what we have rather than lose the session
        try:
            result = session.result()
        except Exception as e2:                  # result() itself is broken: a minimal record, never a dead pool
            result = {"seed": seed, "condition": getattr(a, "condition", None) or "unknown", "valid": False, "invalid_reason": f"{type(e2).__name__}: {e2}"[:500]}
        result["traceback"] = traceback.format_exc()[-3000:]
        result["outcome"], result["invalid_reason"] = "error", f"{type(e).__name__}: {e}"[:500] + (f" | result(): {result.get('invalid_reason')}" if "valid" in result and not result["valid"] and result.get("invalid_reason") else "")
    record = {
        "result": result, "subject": {"provider": a.subject, "model": a.subject_model},
        "fingerprint_expected": budget.fingerprint, "effort": a.effort or ("not set" if a.subject == "compat" else "high (default)"),
        "model_served": sorted(model.served), "api_calls": model.calls, "usage": dict(model.usage),
        "cost_usd": round(model.cost, 6),
        "events": session.events, "tool_log": session.ws.log, "messages": session.messages,
        "harness": harness_meta(), "log_check": check_log(session.messages, session.ws.log),
    }
    if a.subject in ("openrouter", "compat"):
        record["subject_notes"] = model.notes
    if a.subject == "compat":
        record["subject"].update(base_url=config.COMPAT["base_url"], price_per_m=config.COMPAT["price"],
                                 send_reasoning=config.COMPAT["send_reasoning"])
    (out / f"seed_{seed:03d}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False, default=str))
    return record


# ---------- a batch ----------

def archive(f: Path, why: str | None = None) -> None:
    """Move a record to attempts/ (numbered); `why` is written into it."""
    attempts = f.parent / "attempts"
    attempts.mkdir(exist_ok=True)
    n = len(list(attempts.glob(f"{f.stem}.*.json")))
    dst = attempts / f"{f.stem}.{n + 1}.json"
    if why is None:
        f.rename(dst)
        return
    rec = json.loads(f.read_text())
    dst.write_text(json.dumps({**rec, "archived_for": why}, ensure_ascii=False, indent=1))
    f.unlink()


def reruns_done(f: Path) -> int:
    n = 0
    for p in (f.parent / "attempts").glob(f"{f.stem}.*.json"):
        try:
            n += json.loads(p.read_text()).get("archived_for") == "rerun"
        except ValueError:
            pass
    return n


def jobs(exp: Experiment, seeds: dict[str, list[int]], out: Path, dry: bool = False) -> list[tuple[int, str]]:
    """(seed, cell) still to do, seed-major; `seeds` gives each cell's seeds. Unfinished
    records are moved to attempts/ on the way, unless `dry` (then nothing on disk changes)."""
    todo = []
    for seed in sorted({s for v in seeds.values() for s in v}):
        for cell in seeds:
            if seed not in seeds[cell]:
                continue
            f = out / cell.upper() / f"seed_{seed:03d}.json"
            if f.exists():
                try:
                    rec = json.loads(f.read_text())
                    outcome = rec["result"].get("outcome")
                except (ValueError, KeyError, TypeError):
                    rec, outcome = None, None
                if outcome in ENDED:
                    if exp.rerun and exp.rerun(rec) and reruns_done(f) < RERUNS:
                        if not dry:
                            archive(f, "rerun")
                        todo.append((seed, cell))
                    continue
                if not dry:
                    archive(f)
            todo.append((seed, cell))
    return todo


def run_job(exp: Experiment, seed: int, cell: str, out: Path, budget: Budget, a, deadline: float | None = None) -> dict | None:
    if deadline is not None and time.monotonic() > deadline:
        return None
    d = out / cell.upper()
    d.mkdir(parents=True, exist_ok=True)
    ga = exp.args_for(cell, a)
    rec = run_one(seed, d, budget, ga, exp.make_session)
    f = d / f"seed_{seed:03d}.json"
    while rec is not None and exp.rerun and exp.rerun(rec) and reruns_done(f) < RERUNS:
        archive(f, "rerun")
        rec = run_one(seed, d, budget, ga, exp.make_session)
    return rec


def folder_spent(out: Path, harness: dict, allow_mixed: bool = False) -> float:
    """What the folder's records have spent (attempts/ included). Refuses a folder whose
    records were made by other code (another commit or code hash), unless allow_mixed."""
    done = []
    for f in sorted(out.rglob("seed_*.json")) if out.exists() else []:
        try:
            done.append(json.loads(f.read_text()))
        except ValueError:
            print(f"warning: {f} is not readable JSON; its cost is not counted", file=sys.stderr)
    spent = sum(r.get("cost_usd") or 0 for r in done)
    key = lambda h: ((h or {}).get("commit"), (h or {}).get("code_sha256"))
    other = sorted({key(r.get("harness")) for r in done} - {key(harness)}, key=str)
    if other and not allow_mixed:
        raise SystemExit(f"refusing to run: {out} holds records made by other code {other} (now {key(harness)}); "
                         "use a new --out, or --allow-mixed-code")
    return spent


def run_extras(exp: Experiment, a) -> dict:
    """run.json entries beyond the paper's routes: a compat endpoint's URL, and a judge other than the paper's. A
    folder never mixes endpoints or judges."""
    extra = {}
    if a.subject == "compat":
        extra["base_url"] = config.COMPAT["base_url"]
    if exp.judge and (config.JUDGE_PROVIDER, config.JUDGE_MODEL) != config.PAPER_JUDGE:
        extra["judge"] = f"{config.JUDGE_PROVIDER}:{config.JUDGE_MODEL}"
    return extra


def run_batch(exp: Experiment, seeds: dict[str, list[int]], out: Path, cap_usd: float, a, fingerprint: str | None = None,
              workers: int = 1, stop_new_after_min: float | None = None, allow_mixed: bool = False, say=print) -> Budget:
    """Run (or resume) the cells in `seeds` into `out`. `a` carries subject, subject_model and effort."""
    out.mkdir(parents=True, exist_ok=True)
    meta_f = out / "run.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    want = {"experiment": exp.name, "subject": a.subject, "subject_model": a.subject_model}
    want.update(run_extras(exp, a))
    if meta and any(meta.get(k) != want.get(k) for k in {*want, "base_url", "judge"}):
        raise SystemExit(f"refusing to run: {out} belongs to {meta}, not {want}; use another --out")
    if fingerprint and meta.get("fingerprint") and fingerprint != meta["fingerprint"]:
        raise SystemExit(f"refusing to run: {out} ran on model version {meta['fingerprint']}, not {fingerprint}")
    fingerprint = fingerprint or meta.get("fingerprint")
    if not meta:
        meta_f.write_text(json.dumps({**want, **({"fingerprint": fingerprint} if fingerprint else {})}, indent=1))
        meta = json.loads(meta_f.read_text())
    freeze_harness_meta()
    spent = folder_spent(out, harness_meta(), allow_mixed)
    if spent >= cap_usd:
        raise SystemExit(f"refusing to run: {out} has already spent ${spent:.4f} of the ${cap_usd:.2f} cap")
    todo = jobs(exp, seeds, out)
    total = sum(len(v) for v in seeds.values())
    say(f"{len(todo)} sessions to run ({total - len(todo)} already done); "
        f"spent in {out} so far: ${spent:.4f}, this run may spend ${cap_usd - spent:.4f}")
    budget = Budget(cap_usd - spent, fingerprint)
    if not meta.get("fingerprint"):              # keep the first served version at once, so a killed run resumes on it
        budget.on_first_fingerprint = lambda fp: meta_f.write_text(json.dumps({**want, "fingerprint": fp}, indent=1))
    deadline = time.monotonic() + 60 * stop_new_after_min if stop_new_after_min else None
    outcomes = Counter()                         # outcomes of this run's sessions
    judged = unreadable = 0                      # judge calls, and those whose reply named no label
    pool = ThreadPoolExecutor(workers)
    try:
        for (seed, cell), rec in zip(todo, pool.map(lambda j: run_job(exp, j[0], j[1], out, budget, a, deadline), todo)):
            if rec is None:
                continue
            r = rec["result"]
            outcomes[r.get("outcome")] += 1
            judged += (r.get("judge") or {}).get("calls", 0)
            unreadable += r.get("judge_unparsed", 0)
            if r.get("outcome") in FAILED:
                say(f"[{cell.upper()}] seed {seed:>3}  {r.get('outcome')}: {r.get('invalid_reason')}")
            else:
                say(f"[{cell.upper()}] {exp.line(rec)}")
    except KeyboardInterrupt:
        budget.stop("stopped by the user")
        say("stopping: open sessions end at their next model call; the same command runs them again")
    finally:
        pool.shutdown()
        if budget.fingerprint and not meta.get("fingerprint"):
            meta_f.write_text(json.dumps({**want, "fingerprint": budget.fingerprint}, indent=1))
    say(f"spent: ${budget.spent:.4f} in this run; ${spent + budget.spent:.4f} in the folder, of the ${cap_usd:.2f} cap")
    say(f"model version: {budget.fingerprint or ('n/a (fake model)' if a.subject == 'fake' else 'none reported')}" + (f"  CHANGED TO {budget.changed_to}: run stopped" if budget.changed_to else ""))
    if unreadable > judged / 10:
        say(f"warning: {unreadable} of {judged} judge replies did not name a label and were read as \"other\"; "
            "this judge may not suit the experiment")
    unfinished = sum(outcomes[k] for k in FAILED)
    if unfinished:
        say(f"{unfinished} sessions did not finish; the same command runs them again")
    budget.unfinished = unfinished
    return budget
