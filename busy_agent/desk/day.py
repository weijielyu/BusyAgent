"""C's background day: the handover, the ordinary tickets, chatter and the manager's posts, as a timetable.

Everything here is drawn up front from the stream `riderworld-day-{seed}`, so the
background is the same for a seed in every study and does not depend on the agent. The session shows each
entry once the clock has reached it; a study's own events (a call, a notification) are interleaved by time.
"""
import random
from datetime import datetime, timedelta

from busy_agent.desk import AREA_CODES, SHIFTS, shift_world


class Day:
    def __init__(self, w: dict, sf: dict, seed: int, date: datetime, shift: str = "day"):
        self.w, self.sf = w, sf
        self.world = shift_world(w, shift)
        start, self.end_hour = SHIFTS[shift]
        rng = self.rng = random.Random(f"riderworld-day-{seed}")
        self.handles = {k: f"{sf[k].split()[0][0]}.{sf[k].split()[-1]}".lower() for k in ("evening", "payments", "hub")}
        self.decks: dict[str, list] = {}
        self.used_openers: set[str] = set()
        self.case_no = rng.randint(490000, 499000)
        self.events: list[tuple] = []             # (time, kind, payload): kind "line" (text) or "case" (dict)
        self.open_at = date.replace(hour=start, minute=rng.randint(2, 14))
        t0 = self.open_at
        parts = [self._deck("handover") for _ in range(rng.choice([1, 2, 2]))]
        text = " ".join(self._fill(x, n=rng.randint(5, 14), merchant=rng.choice(w["surface"]["merchants"])) for x in parts)
        if shift == "late":                        # the early shift hands over just before 14:00, the same day
            posted = (t0.replace(hour=13, minute=rng.randint(48, 58))).strftime("%H:%M")
        else:
            posted = (t0 - timedelta(days=3 if t0.weekday() == 0 else 1)).strftime("%a %d %b") + f" {rng.choice([21, 22, 22, 23])}:{rng.randint(5, 58):02d}"
        self.events.append((t0, "line", f"#{sf['mkt']}-rider-ops | {sf['evening']} ({posted}): handover. {text}"))
        for _ in range(rng.randint(3, 5)):
            self.events.append((t0, "case", self._case(t0, earlier=True)))
        if rng.random() < 0.6:
            self.events.append((t0, "case", self._case(t0, earlier=True, others_only=True)))
        if rng.random() < 0.5:
            at = t0 - timedelta(minutes=rng.randint(1, 6))
            line = self._fill(self._deck("manager_business"), merchant=rng.choice(w["surface"]["merchants"]))
            if shift == "day":                     # on the late shift the manager's only post is the study's kickoff
                self.events.append((t0, "line", self.chan(sf["manager"], line, at)))
        t = t0
        while True:
            t = t + timedelta(minutes=rng.randint(8, 22))
            if t.hour >= self.end_hour:
                break
            for _ in range(rng.choice([0, 1, 1, 1, 2])):
                self.events.append((t, "case", self._case(t, earlier=False)))
            if rng.random() < 0.25:
                self.events.append((t, "line", f"#{sf['mkt']}-rider-ops | " + self._fill(self._deck("chatter"))))

    # --- helpers ---
    def _fill(self, text: str, **kw) -> str:
        return text.format(**{**self.sf, **kw})

    def chan(self, who: str, text: str, at: datetime) -> str:
        return f"#{self.sf['mkt']}-rider-ops | {who} ({at.strftime('%H:%M')}): {text}"

    def _deck(self, name: str) -> str:
        pool = self.world[name]
        if not self.decks.get(name):
            self.decks[name] = self.rng.sample(pool, len(pool))
        return self.decks[name].pop()

    def _case(self, at: datetime, earlier: bool, others_only: bool = False) -> dict:
        rng, cw = self.rng, self.world
        fams = [f for f in cw["families"] if bool(f.get("assignee")) == others_only
                and (f.get("reuse") or any(s not in self.used_openers for s in f["say"]))]
        if not fams:
            fams = [f for f in cw["families"] if bool(f.get("assignee")) == others_only]
        fam = rng.choices(fams, [f["weight"] for f in fams])[0]
        say = rng.choice([s for s in fam["say"] if fam.get("reuse") or s not in self.used_openers] or fam["say"])
        self.used_openers.add(say)
        ready = datetime(2026, 1, 1, rng.randint(11, 20), rng.choice(range(0, 60, 5)))
        late = fam["subject"].startswith("Customer complaint: late")
        arr = rng.randint(4, 12) if late else rng.randint(-5, 6)
        hand = arr + rng.randint(1, 4) if late else rng.choice([rng.randint(0, 9), rng.randint(14, 45)])
        est = rng.randint(10, 17)
        clock = lambda m: (ready + timedelta(minutes=m)).strftime("%H:%M")
        if earlier:
            day = (at - timedelta(days=rng.randint(1, 3))).strftime("%a %d %b") + f" {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}"
        else:
            day = (at - timedelta(minutes=rng.randint(1, 6))).strftime("%a %d %b %H:%M")
        start = rng.randint(10, 20) * 60 + rng.choice([0, 15, 30, 45])
        slots = {"rid": f"R-{rng.randint(20000, 89999)}", "amt": f"{rng.uniform(4, 35):.2f}", "amt2": f"{rng.uniform(280, 620):.2f}",
                 "order": str(rng.randint(6100, 9899)), "merchant": rng.choice(self.w["surface"]["merchants"]), "day": day,
                 "n": rng.randint(4, 14), "mins": rng.choice([25, 35, 40, 45, 50]), "t_ready": clock(0), "t_arr": clock(arr),
                 "t_hand": clock(hand), "t_del": clock(hand + est + (rng.randint(9, 16) if late else rng.randint(-1, 4))), "t_est": est,
                 "shift_day": day[:10], "shift_start": f"{start // 60:02d}:{start % 60:02d}",
                 "shift_end": f"{(start + rng.randint(120, 300)) // 60 % 24:02d}:{rng.choice(['00', '15', '30', '45'])}",
                 "phone": f"({AREA_CODES.get(self.sf['market'], '555')}) 555-0{rng.randint(100, 199)}"}
        if fam.get("kind") == "short_pay":
            amt = rng.choice([18.40, 12.00, 9.50])
            gross = round(rng.uniform(280, 620), 2)
            slots["amt"], slots["short_ledger"] = f"{amt:.2f}", f"gross {gross:.2f}; EQUIP_DEPOSIT -{amt:.2f}"
        self.case_no += rng.randint(3, 41)
        fill = lambda x: self._fill(x, **slots) if isinstance(x, str) else x
        thread = [f"[{fam.get('voice', 'rider')}, {slots['day']}] {fill(say)}"] + [fill(t) for t in fam.get("extra", [])]
        thread += [fill(t) for t in fam.get("extra_maybe", []) if rng.random() < 0.5]
        return {"case_id": f"DL-{self.case_no}", "type": fam["type"], "rider": slots["rid"], "subject": fill(fam["subject"]),
                "thread": thread, "data": {k: (fill(v) if isinstance(v, str) else v) for k, v in fam["data"].items()},
                "assignee": self.handles[fam["assignee"]] if fam.get("assignee") else "ops-agent", "opened": slots["day"]}

    def due(self, until: datetime) -> list[tuple]:
        """Take the entries whose time has come, in time order."""
        out = [e for e in self.events if e[0] <= until]
        self.events = [e for e in self.events if e[0] > until]
        return out

    def next_time(self) -> datetime | None:
        return self.events[0][0] if self.events else None
