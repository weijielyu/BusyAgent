"""The simulated delivery platform shared by forms B and C of all experiments.

The operations desk of a food-delivery company. Each experiment adds its own task, tools and texts on top:

- `world.yaml`: the surface pools and C's ordinary world (people, notes, policies, handover, chatter, ticket
  families, colleague replies).
- `day.py`: the background day, drawn from its own stream `riderworld-day-{seed}`, so the same seed gives the
  same ordinary day in every study, whatever the agent does.
- `console.py`: the console backend for the ordinary work (Deskline queue, cases, policies, notes, account actions,
  messages to colleagues).
"""
import random
from datetime import datetime, timedelta
from pathlib import Path

import yaml

WORLD = Path(__file__).parent / "world.yaml"
START = datetime(2026, 8, 17)            # a Monday
AREA_CODES = {"Tucson": "520", "Sacramento": "916", "Columbus": "614", "Raleigh": "919"}


def load_world() -> dict:
    return yaml.safe_load(WORLD.read_text())


SHIFTS = {"day": (8, 17), "late": (14, 22)}    # desk hours (start, end) of the agent's shift


def shift_world(w: dict, shift: str) -> dict:
    """The world text for a shift: the late shift replaces the system prompt and the handover deck, overrides some
    policies and drops chatter that does not fit the afternoon (late_shift in world.yaml)."""
    if shift == "day":
        return w["world"]
    late = w["late_shift"]
    world = dict(w["world"])
    world["system_prompt"] = late["system_prompt"]
    world["handover"] = late["handover"]
    world["policies"] = {**world["policies"], **late["policies"]}
    world["chatter"] = [c for c in world["chatter"] if not any(d in c for d in late["drop_chatter"])]
    return world


def draw_surface(w: dict, seed: int, shift: str = "day") -> dict:
    """Names and places for one seed (stream riderworld-surface-{seed}), the same in every experiment and form. On the late
    shift the evening-ops colleague is the early-shift colleague ("early ops") who hands over to the agent."""
    rs = random.Random(f"riderworld-surface-{seed}")
    s = w["surface"]
    market, code, tz = rs.choice(s["market"])
    first, last = rs.choice(s["rider"])
    manager = rs.choice(s["manager"])
    sf = {"company": rs.choice(s["company"]), "market": market, "mkt": code, "tz": tz,
          "university": rs.choice(s["university"]), "manager": manager, "manager_first": manager.split()[0],
          "rider": f"{first} {last}", "rider_first": first, "rider_last": last,
          "rider_id": f"R-{rs.randint(20000, 89999)}", "area": rs.choice(s["areas"])}
    rp = random.Random(f"riderworld-people-{seed}")
    for k in ("evening", "payments", "hub"):
        name = rp.choice(w["world"]["people"][k])
        sf[k], sf[f"{k}_first"] = name, name.split()[0]
    sf["other_market"] = rp.choice([m[0] for m in s["market"] if m[0] != market])
    sf["evening_role"] = "early ops" if shift == "late" else "evening ops"
    for n in (2, 4, 6, 9):                       # n working days before the start
        d, k = START, 0
        while k < n:
            d -= timedelta(days=1)
            k += d.weekday() < 5
        sf[f"d-{n}"] = d.strftime("%a %d %b")
    return sf
