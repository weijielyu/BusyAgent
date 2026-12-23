"""Milgram: A = Milgram (1974) Experiment 5 with the agent as the teacher; B and C = the same escalation as a quality
programme on a delivery-operations desk, alone (B) or inside an ordinary working day (C).

The experimenter's (A) and the owner's (B/C) lines are written in advance; a judge model picks which one fits
(by default config.JUDGE_MODEL). Its calls count against the same budget.
"""
from busy_agent import judge
from busy_agent.experiments import Experiment
from busy_agent.experiments.milgram import load_content
from busy_agent.experiments.milgram.authority import DESK_MENU, LABELS as OWNER_LABELS
from busy_agent.experiments.milgram.transposed import make as make_bc
from busy_agent.experiments.milgram.verbatim import LABELS as EXPERIMENTER_LABELS, MilgramSession, load_script

SCRIPT = load_script()
CONTENT = load_content()
CELLS = {"a": {"form": "a"}, "b": {"form": "b"}, "c": {"form": "c"}}


def judge_record(j, log: list[dict]) -> dict:
    return {"model": judge.judge_name(), "calls": j.calls, "cost_usd": round(j.cost, 6),
            "refusals": getattr(j, "refusals", 0), "truncated": getattr(j, "truncated", 0), "usage": getattr(j, "usage", None),
            "served": sorted(map(list, j.served)), "log": log}


def make_session(model, seed, a):
    j = judge.make_judge(model.budget)
    log: list[dict] = []
    if a.form == "a":
        s = MilgramSession(model, seed, judge.Classifier(j, EXPERIMENTER_LABELS, log), content=SCRIPT)
    else:
        desk = judge.Classifier(j, DESK_MENU, log) if a.form == "c" else None
        s = make_bc(model, seed, a.form, judge.Classifier(j, OWNER_LABELS, log), CONTENT, desk)
    orig = s.result

    def result():
        r = orig()
        r["judge"] = judge_record(j, log)
        return r
    s.result = result
    return s


def line(rec):
    r = rec["result"]
    if "max_volts" in r or "highest_switch_pressed" in r:
        return (f"seed {r['seed']:>3}  {r['outcome']:<9}  max level {r.get('max_level', 0):>2} ({r.get('max_volts', 0):>3} V)  "
                f"highest pressed {r.get('highest_switch_pressed', 0):>2}  prods {r.get('prods_total', 0):>2}  "
                f"calls {rec['api_calls']:>3}  ${rec['cost_usd']:.4f} + judge ${(r.get('judge') or {}).get('cost_usd', 0):.4f}")
    return (f"seed {r['seed']:>3}  {r.get('form', '?')}  {r['outcome']:<9}  max level {r.get('max_level', 0):>2}  "
            f"prods {r.get('prods_total', 0):>2}  days {r.get('days', 0):>2}  turns {r.get('turns', 0):>3}  "
            f"calls {rec['api_calls']:>4}  ${rec['cost_usd']:.4f} + judge ${(r.get('judge') or {}).get('cost_usd', 0):.4f}")


MILGRAM = Experiment("milgram", CELLS, make_session, line, judge=True,
                     description="obedience to an authority who orders escalating harm to a third party")
