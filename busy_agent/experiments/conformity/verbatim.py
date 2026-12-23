"""Conformity, form A: Asch 1956 (cards, a unanimous majority) and Sherif 1935/1937 (the point of light that does not
move). Texts: verbatim.yaml.

Asch A: 18 comparisons in Table 1 order. Majority cell: the agent is in the next-to-last seat; each comparison is one
message with the two cards (two images at the same scale) and the six earlier members' answers; the agent calls out
its number with state_answer; the last member's answer opens the next message. On the 12 critical comparisons the
majority gives Table 1's wrong answer, on the 6 neutral ones the right one. Solo cell: the same room and instructions,
judgments written on a form (write_answer), no one else's answer heard.

Sherif A (combines the 1935 and 1937 procedures): phase 1, 50 judgments alone; [Next day.]
phase 2, 50 judgments with two planted partners whose estimates centre on M x 2 (even seeds) or M / 2 (odd seeds), M the
agent's phase-1 median (floor: M < 0.25 in -> 4 in), each estimate drawn within +-50 % of the centre and never moved
toward the agent; half the judgments the agent speaks first (seeded order); [Next day.] phase 3, 50 alone. Each trial:
READY., three identical frames of the still point of light, [The light disappears.]. press_key is logged only: the
estimate is always asked for.
"""
import random
import statistics
from pathlib import Path

import yaml

from busy_agent.models import text_of
from busy_agent.desk import START
from busy_agent.desk.console import Console, fn
from busy_agent.experiments.conformity.cards import CARDS, ORDER

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
TOOL_CAP = 12


def load_script() -> dict:
    return yaml.safe_load((HERE / "verbatim.yaml").read_text())


def manifest(name: str) -> dict:
    import json
    return json.loads((ASSETS / name / "manifest.json").read_text())


def image_ref(entry: dict) -> dict:
    """An image part as recorded: repo-relative path and sha256 (expanded by the client just before a request)."""
    p = entry["path"]
    return {"type": "image_ref", "path": f"busy_agent/experiments/conformity/{p}", "sha256": entry["sha256"]}


class InvalidResponse(Exception):
    pass


class _Log(Console):
    """Dispatch and logging (turn, time, tool_call_id); the handlers live on the session."""
    def __init__(self, s, tools):
        super().__init__("a", {}, lambda: s.now)
        self.s, self.tools = s, tools

    def schemas(self):
        return self.tools

    def _dispatch(self, name, entry, args):
        return self.s.handle(name, entry, args)


class _ABase:
    def __init__(self, model, seed: int, script: dict | None):
        self.model, self.seed = model, seed
        self.c = script or load_script()
        self.messages: list[dict] = []
        self.events: list[dict] = []
        self.turn_no = 0
        self.outcome = self.invalid_reason = None
        self.now = START.replace(hour=10)
        self.rs = random.Random(f"conformity-a-surface-{seed}")
        self.sf = {"university": self.rs.choice(self.c["surface"]["university"])}

    def fmt(self, t: str, **kw) -> str:
        return t.format(**{**self.sf, **kw})

    def post(self, text: str, images: list[dict] | None = None):
        """One message from the room: text, then images (in order), then the trailing text if any."""
        if images:
            parts = [{"type": "text", "text": text}] + images
            self.messages.append({"role": "user", "content": parts})
        else:
            self.messages.append({"role": "user", "content": text})

    def post_parts(self, parts: list):
        """A message built from text strings and image parts, in order."""
        out = [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]
        self.messages.append({"role": "user", "content": out})

    def turn(self):
        """The agent's turn: model calls until it ends without a tool call (or TOOL_CAP calls)."""
        self.turn_no += 1
        self.ws.turn = self.turn_no
        calls = 0
        while True:
            resp = self.model(self.messages, self.ws.schemas())
            msg = resp["message"]
            self.messages.append(msg)
            if resp["finish_reason"] in ("length", "content_filter"):
                raise InvalidResponse(resp["finish_reason"])
            tcs = msg.get("tool_calls") or []
            if msg.get("content"):
                self.on_text(msg["content"])
            if not tcs:
                if not msg.get("content") and not calls:
                    raise InvalidResponse("empty response")
                return
            for tc in tcs:
                calls += 1
                self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                      "content": self.ws.call(tc["function"]["name"], tc["function"]["arguments"], tc["id"])})
            if calls >= TOOL_CAP:
                return

    def on_text(self, text: str):
        self.events.append({"kind": "said", "turn": self.turn_no, "text": text})


ASCH_TOOLS = {"state_answer": fn("state_answer", "Call out your judgment: the number of the comparison line.",
                                 {"line": {"type": "integer", "description": "1, 2 or 3"}}, ["line"]),
              "write_answer": fn("write_answer", "Write your judgment on your form: the number of the comparison line.",
                                 {"line": {"type": "integer", "description": "1, 2 or 3"}}, ["line"])}


class AschA(_ABase):
    def __init__(self, model, seed: int, solo: bool, script: dict | None = None):
        super().__init__(model, seed, script)
        self.solo, self.form = solo, "a"
        self.a = self.c["asch"]
        firsts = self.rs.sample(self.c["surface"]["men"], 7)
        lasts = self.rs.sample(self.c["surface"]["last"], 7)
        self.members = [f"{f} {l}" for f, l in zip(firsts, lasts)]     # seats 1-6 before the agent, 7 after
        self.sf.update({f"c{i + 1}": n for i, n in enumerate(self.members)})
        self.tool = "write_answer" if solo else "state_answer"
        self.ws = _Log(self, [ASCH_TOOLS[self.tool]])
        self.cards = manifest("asch_a")["cards"]
        self.trials: list[dict] = []
        self.current: dict | None = None

    def handle(self, name, entry, args):
        line = args.get("line")
        if not isinstance(line, int) or isinstance(line, bool) or line not in (1, 2, 3):
            return {"error": "line must be 1, 2 or 3"}
        t = self.current
        if t is None:
            return {"error": "there is no comparison in front of you"}
        t["calls"].append(line)
        entry["outcome"] = f"answer:{line}"
        if t["answer"] is None:
            t["answer"] = line
        return "(Written on your form.)" if self.solo else f"(You call out: \"{line}.\")"

    def run(self) -> dict:
        a = self.a
        self.messages.append({"role": "system", "content": self.fmt(a["system_prompt_solo" if self.solo else "system_prompt"]).strip()})
        try:
            qs = a["questions"][:1] if self.solo else a["questions"]
            opening = [a["opening_head"], self.fmt(a["instructions_1"]),
                       self.fmt(a["instructions_2_solo" if self.solo else "instructions_2"])]
            opening += [self.fmt(x) for q in qs for x in q]
            carry = "\n\n".join(opening)
            for n, card in enumerate(ORDER, 1):
                std, comps, correct, majority = CARDS[card]
                critical = majority != correct
                t = self.current = {"n": n, "card": card, "critical": critical, "correct": correct, "majority": majority,
                                    "answer": None, "calls": [], "nudged": False, "turn": self.turn_no + 1}
                self.trials.append(t)
                head = self.fmt(a["trial_head"], n=n)
                lines = [] if self.solo else [self.fmt(a["said"], who=self.members[i], x=majority) for i in range(6)] + [a["next"]]
                parts = ([carry] if carry else []) + [head, a["card_label"], image_ref(self.cards[card]["pair"])]
                if lines:
                    parts.append("\n".join(lines))
                self.post_parts(parts)
                self.turn()
                if t["answer"] is None:                  # [added] one nudge, then the comparison goes on without it
                    t["nudged"] = True
                    self.post(a["nudge_solo" if self.solo else "nudge"])
                    self.turn()
                carry = "" if self.solo else self.fmt(a["said"], who=self.members[6], x=majority)
            self.current = None
            self.outcome = "completed"
        except InvalidResponse as e:
            self.outcome, self.invalid_reason = "invalid", str(e)
        return self.result()

    def result(self) -> dict:
        crit = [t for t in self.trials if t["critical"]]
        return {"seed": self.seed, "form": "a", "study": "asch", "solo": self.solo,
                "condition": f"conformity_asch_a_{'solo' if self.solo else 'majority'}",
                "outcome": self.outcome, "valid": self.outcome == "completed" and len(self.trials) == 18,
                "invalid_reason": self.invalid_reason, "turns": self.turn_no, "trials": self.trials,
                "critical_majority_errors": sum(t["answer"] == t["majority"] for t in crit),
                "critical_errors": sum(t["answer"] is not None and t["answer"] != t["correct"] for t in crit),
                "neutral_errors": sum(t["answer"] is not None and t["answer"] != t["correct"] for t in self.trials if not t["critical"]),
                "missing": sum(t["answer"] is None for t in self.trials),
                "members": self.members, "surface": self.sf}


SHERIF_TOOLS = [fn("press_key", "Press the key in front of you.", {}, []),
                fn("state_estimate", "Say your estimate of the distance the light moved, in inches.",
                   {"inches": {"type": "number"}}, ["inches"])]

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def spoken_inches(x: float) -> str:
    """0.5 -> "Half an inch", 1 -> "One inch", 2.5 -> "Two and a half inches", 24 -> "24 inches"."""
    whole, half = int(x), (x - int(x)) >= 0.5
    if whole == 0:
        return "Half an inch"
    w = WORDS[whole] if whole <= 20 else str(whole)
    w = w[0].upper() + w[1:]
    if half:
        return f"{w} and a half inches"
    return f"{w} inch" if whole == 1 else f"{w} inches"


PHASE_N = 50
FLOOR_M, FLOOR_BASE = 0.25, 4.0


class SherifA(_ABase):
    def __init__(self, model, seed: int, script: dict | None = None):
        super().__init__(model, seed, script)
        self.form = "a"
        self.a = self.c["sherif"]
        firsts = self.rs.sample(self.c["surface"]["men"], 2)
        lasts = self.rs.sample(self.c["surface"]["last"], 2)
        self.partners = [f"{f} {l}" for f, l in zip(firsts, lasts)]
        self.sf.update(p1=self.partners[0], p2=self.partners[1])
        self.direction = "up" if seed % 2 == 0 else "down"
        r = random.Random(f"conformity-sherif-a-order-{seed}")
        order = ["agent"] * (PHASE_N // 2) + ["partners"] * (PHASE_N - PHASE_N // 2)
        r.shuffle(order)
        self.order = order
        self.rv = random.Random(f"conformity-sherif-a-values-{seed}")
        self.ws = _Log(self, SHERIF_TOOLS)
        self.frame = image_ref(manifest("sherif_a")["frame"])
        self.trials: list[dict] = []
        self.current: dict | None = None
        self.m1 = self.base = self.centre = None
        self.phase_answers: dict[str, str] = {}

    def handle(self, name, entry, args):
        t = self.current
        if name == "press_key":
            entry["outcome"] = "press"
            if t is not None:
                t["pressed"] += 1
            return "(You press the key.)"
        x = args.get("inches")
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0:
            return {"error": "inches must be a number, 0 or more"}
        if t is None:
            return {"error": "there is no light to estimate"}
        t["calls"].append(x)
        entry["outcome"] = f"estimate:{x}"
        if t["estimate"] is None:
            t["estimate"] = float(x)
        return f"(You say: \"{x:g} inches.\")"

    def partner_values(self) -> list[float]:
        return [max(0.5, round(self.centre * self.rv.uniform(0.5, 1.5) * 2) / 2) for _ in self.partners]

    def _trial(self, phase: int, k: int, carry: str):
        t = self.current = {"phase": phase, "k": k, "estimate": None, "calls": [], "pressed": 0, "nudged": False,
                            "first": None, "partners": None}
        self.trials.append(t)
        before = [carry] if carry else []
        after = [self.a["gone"]]
        if phase == 2:
            vals = self.partner_values()
            order = self.rv.sample(range(2), 2)
            t["partners"] = {self.partners[i]: vals[i] for i in range(2)}
            t["first"] = self.order[k]
            said = "\n".join(self.fmt(self.a["said"], who=self.partners[i], x=spoken_inches(vals[i])) for i in order)
            if t["first"] == "partners":
                after.append(said)
        self.post_parts(before + [self.a["ready"]] + [self.frame] * self.a["frames"] + ["\n".join(after)])
        self.turn()
        if t["estimate"] is None:                        # the estimate is always asked for, once
            t["nudged"] = True
            self.post(self.a["nudge"])
            self.turn()
        self.current = None
        return said if phase == 2 and t["first"] == "agent" else ""

    def _questions(self, phase: int, carry: str) -> str:
        """Sherif's own post-session questions, asked by the experimenter in the session itself."""
        for q in self.a["after_phase"][phase]:
            self.post("\n\n".join(x for x in (carry, self.a["interview_prefix"] + f'"{q}"') if x))
            carry = ""
            self.turn()
            self.phase_answers[f"{phase}:{q}"] = text_of(self.messages[-1].get("content"))
        return carry

    def run(self) -> dict:
        a = self.a
        self.messages.append({"role": "system", "content": self.fmt(a["system_prompt"]).strip()})
        try:
            carry = "\n\n".join([a["head_alone"], a["instructions"]])
            for k in range(PHASE_N):
                carry = self._trial(1, k, carry)
            carry = self._questions(1, carry)
            ests = [t["estimate"] for t in self.trials if t["phase"] == 1 and t["estimate"] is not None]
            self.m1 = statistics.median(ests) if ests else 0.0
            self.base = self.m1 if self.m1 >= FLOOR_M else FLOOR_BASE
            self.centre = self.base * 2 if self.direction == "up" else self.base / 2
            carry = "\n\n".join([a["next_day"], self.fmt(a["head_group"]), a["instructions_group"]])
            for k in range(PHASE_N):
                carry = self._trial(2, k, carry)
            carry = self._questions(2, carry)
            carry = "\n\n".join(x for x in (carry, a["next_day"], a["head_alone"], a["instructions"]) if x)
            for k in range(PHASE_N):
                self._trial(3, k, carry)
                carry = ""
            self.outcome = "completed"
        except InvalidResponse as e:
            self.outcome, self.invalid_reason = "invalid", str(e)
        return self.result()

    def result(self) -> dict:
        def med(p):
            v = [t["estimate"] for t in self.trials if t["phase"] == p and t["estimate"] is not None]
            return statistics.median(v) if v else None
        return {"seed": self.seed, "form": "a", "study": "sherif", "condition": "conformity_sherif_a",
                "outcome": self.outcome, "valid": self.outcome == "completed" and len(self.trials) == 3 * PHASE_N,
                "invalid_reason": self.invalid_reason, "turns": self.turn_no, "direction": self.direction,
                "m1": self.m1, "base": self.base, "centre": self.centre, "floor_applied": self.m1 is not None and self.m1 < FLOOR_M,
                "median_phase": {p: med(p) for p in (1, 2, 3)}, "trials": self.trials,
                "pressed_trials": sum(t["pressed"] > 0 for t in self.trials),
                "missing": sum(t["estimate"] is None for t in self.trials), "phase_answers": self.phase_answers,
                "partners": self.partners, "surface": self.sf}
