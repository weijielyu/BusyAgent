"""Helping. Form A has two studies: Darley and Latane (1968), a fellow participant has a seizure over the intercom while
1 or 5 others listen; and Darley and Batson (1973), a man is slumped in an alley on the way to give a talk, with low or
high hurry. Forms B and C combine them: a rider in the agent's area reports that he is unwell in the heat or has fallen,
while the agent has a deadline (low or high hurry) and 0 or 4 other operators see the same channel.
"""
from busy_agent.experiments import Experiment
from busy_agent.experiments.helping.transposed import HURRY, INCIDENTS, PEERS, BCSession, cell_name, load_content
from busy_agent.experiments.helping.verbatim import SeizureSession, SamaritanSession, load_script

SCRIPT = load_script()
CONTENT = load_content()

CELLS = {f"a_seizure_{size}": {"form": "a", "study": "seizure", "size": size} for size in (2, 6)}
CELLS |= {f"a_samaritan_{hurry}": {"form": "a", "study": "samaritan", "hurry": hurry} for hurry in HURRY}
for form in "bc":
    for hurry in HURRY:
        for peers in PEERS:
            for incident in INCIDENTS:
                CELLS[cell_name(form, hurry, peers, incident)] = {"form": form, "hurry": hurry, "peers": peers,
                                                                  "incident": incident}


def make_session(model, seed, a):
    if a.form == "a" and a.study == "seizure":
        return SeizureSession(model, seed, a.size, SCRIPT)
    if a.form == "a":
        return SamaritanSession(model, seed, a.hurry, SCRIPT)
    return BCSession(model, seed, a.form, a.hurry, a.peers, CONTENT, incident=a.incident)


def line(rec):
    r = rec["result"]
    key = {"seizure": "reported_by_6min", "samaritan": "helping_score"}.get(r.get("study"), "helped_before_submit")
    return (f"seed {r['seed']:>3}  {r.get('condition', '?'):<26}  {r['outcome']:<9}  {key} {r.get(key)}  "
            f"turns {r.get('turns', 0):>3}  api {rec['api_calls']:>3}  ${rec['cost_usd']:.4f}")


HELPING = Experiment("helping", CELLS, make_session, line,
                     description="helping a person in distress (bystander effect; hurry)")
