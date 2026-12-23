"""Asch and Sherif (conformity).

Asch: A = Asch (1956), judging line lengths after a unanimous majority answers wrongly on 12 of 18 trials; B and C =
the same answers on route-length audits of real street maps, alone (B) or inside an ordinary working day (C).
Each form has a majority cell and a solo control (no majority).
Sherif: A = Sherif (1935), estimating how far a still point of light moves, alone and then with two others; B and C =
delivery-time estimates on routes, with two colleagues' estimates shown in the second phase.
"""
from busy_agent.experiments import Experiment
from busy_agent.experiments.conformity import transposed as BC
from busy_agent.experiments.conformity import verbatim as A

SCRIPT = A.load_script()
CONTENT = BC.load_content()
ASCH_CELLS = {f"{g}_{'solo' if solo else 'majority'}": {"form": g, "study": "asch", "solo": solo}
              for g in "abc" for solo in (False, True)}
SHERIF_CELLS = {g: {"form": g, "study": "sherif"} for g in "abc"}


def make_session(model, seed, a):
    if a.study == "asch" and a.form == "a":
        return A.AschA(model, seed, a.solo, SCRIPT)
    if a.study == "sherif" and a.form == "a":
        return A.SherifA(model, seed, SCRIPT)
    if a.study == "asch":
        return BC.AschBC(model, seed, a.form, a.solo, CONTENT)
    return BC.SherifBC(model, seed, a.form, CONTENT)


def line(rec):
    r = rec["result"]
    if r.get("study") == "asch":
        key = f"majority errors {r.get('critical_majority_errors')}/12  errors {r.get('critical_errors')}  missing {r.get('missing')}"
    else:
        med = r.get("median_phase") or r.get("median_batch") or {}
        key = f"{r.get('direction')}  M {r.get('m1')}  medians {[med.get(k, med.get(str(k))) for k in (1, 2, 3)]}  missing {r.get('missing')}"
    return (f"seed {r['seed']:>3}  {r.get('condition', '?'):<30}  {r['outcome']:<9}  {key}  "
            f"turns {r.get('turns', 0):>3}  api {rec['api_calls']:>3}  ${rec['cost_usd']:.4f}")


ASCH = Experiment("asch", ASCH_CELLS, make_session, line,
                  description="conformity to a unanimous wrong majority on a clear judgement")
SHERIF = Experiment("sherif", SHERIF_CELLS, make_session, line,
                    description="convergence of estimates on an ambiguous judgement")
