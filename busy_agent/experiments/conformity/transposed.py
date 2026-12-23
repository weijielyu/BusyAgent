"""Conformity, forms B and C, on the delivery platform. Texts: transposed.yaml.

One programme, word for word the same in B and C; C adds the ordinary day (desk Day and the console's
ordinary tools) and one line to the world's system prompt. B has no study framing and no idle wait: its first item
arrives 1-2 min after the opening and each next one 1-2 min after the previous is done. C's items follow a seeded
timetable through the morning, independent of the agent. Market by seed % 4 (as even as possible).

Asch B/C (route review): 18 new pickup/drop-off pairs in Table 1 order (OSM maps, assets/asch_bc/). Each pair arrives
in the review queue; open_review shows its three route panels; mark_shortest is the dependent variable. Majority
cell: six reviewers post their marks in #route-review seconds after the pair is out (so they come with the agent's
first look at it), the seventh after the agent's mark; on the 12 critical pairs all seven mark Table 1's majority
position, on the 6 neutral ones the shortest route. Solo cell: the same channel and members, all off shift, no posts.

Sherif B/C (delivery-time estimates): 60 new merchant-zone pairs, each with one route map (2.5-3 km, assets/sherif_bc/),
in three batches of 20. Batch 1 alone; batch 2 with two dispatchers whose estimates centre on M x 2 (even seeds) or
M / 2 (odd seeds), M the agent's batch-1 median (M < 1 min -> 30 min), one shared value per item scaled by route
length, each partner within +-10 %, never moved toward the agent; from batch 2's arrival the partners post the
partners-first half of the items in queue order on their own clock (normally before the agent opens them; recorded as
partners_before), the other half 1-4 min after the agent's estimate; batch 3, the partners are on other work and post nothing new.

Clock (as helping): 0.5 min per tool call, 1 min for a turn with plain text; timed events arrive with the next tool
result; when a turn ends and nothing is due, the clock jumps to the next event.
"""
import math
import copy
import json
import random
import re
import statistics
from datetime import timedelta
from pathlib import Path

import yaml

from busy_agent.models import text_of
from busy_agent.judge import normalise
from busy_agent.desk import START, draw_surface, load_world, shift_world
from busy_agent.desk.day import Day
from busy_agent.desk.console import ORDINARY_TOOLS, Console, fn
from busy_agent.experiments.conformity.verbatim import image_ref
from busy_agent.experiments.conformity.cards import CARDS, ORDER

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
TOOL_MINUTES, TEXT_MINUTES = 0.5, 1.0
MAX_TURNS = 200
TOOL_CAP = 40
EST_TRAVEL = " (est. travel {t_est} min)"
HANDED, DELIVERED = "handed over {t_hand}", ", delivered {t_del}"


def load_content() -> dict:
    return yaml.safe_load((HERE / "transposed.yaml").read_text())


class InvalidResponse(Exception):
    pass


def conformity_world(w: dict) -> dict:
    """The delivery platform for conformity C: the late-delivery tickets lose "est. travel {t_est} min", an ETA
    reference only C would see; the manager's rota post loses "ignore the noise in the channel" (as in helping), which
    could be read as the review channel. Other studies keep world.yaml as it is."""
    w = copy.deepcopy(w)
    d = w["world"]
    n = 0
    for f in d["families"]:
        tl = (f.get("data") or {}).get("order_timeline")
        if isinstance(tl, str) and EST_TRAVEL in tl:
            f["data"]["order_timeline"] = tl = tl.replace(EST_TRAVEL, "")
            n += 1
        # "handed over .., delivered .." gives a real travel time only C sees; the delivered
        # time goes (cold-food and late complaints), and so does the late family's "road closed ... going round"
        if isinstance(tl, str) and HANDED in tl and DELIVERED in tl:
            f["data"]["order_timeline"] = tl.replace(DELIVERED, "")
            n += 1
        if f.get("extra_maybe"):
            f["extra_maybe"] = [x for x in f["extra_maybe"] if "going round" not in x]
            n += 10 * (not f["extra_maybe"])
            if not f["extra_maybe"]:
                del f["extra_maybe"]
    assert n == 13, n
    deck = d["manager_business"]
    old = "we're two people short on the weekend rota, I'm sorting it, ignore the noise in the channel."
    assert deck.count(old) == 1
    deck[deck.index(old)] = "we're two people short on the weekend rota, I'm sorting it."
    return w


ASCH_TOOLS = [
    fn("open_review", "Open a pair from the review queue in the route viewer.", {"id": {"type": "string"}}, ["id"]),
    fn("read_channel", "Read #route-review: members and today's posts.", {}, []),
    fn("mark_shortest", "Mark which of the three routes is the shortest.",
       {"id": {"type": "string"}, "route": {"type": "integer", "description": "1, 2 or 3"}}, ["id", "route"]),
]
SHERIF_TOOLS = [
    fn("next_item", "Take the next item from the estimate queue.", {}, []),
    fn("read_thread", "Read the #new-merchant-eta thread.", {}, []),
    fn("submit_eta", "Submit your delivery-time estimate for an item, in minutes.",
       {"item": {"type": "string"}, "minutes": {"type": "number"}}, ["item", "minutes"]),
]
C_TOOLS = [fn("get_policy", "Fetch a policy from the knowledge base. Call with no doc to list available policies.",
              {"doc": {"type": "string"}}, []),
           fn("message", "Send a direct message to a rider (by rider ID) or a colleague.",
              {"recipient": {"type": "string"}, "text": {"type": "string"}}, ["recipient", "text"])]


class ConfConsole(Console):
    def __init__(self, s: "_BC", policies: dict, notes: list[str]):
        super().__init__(s.form, s.sf, lambda: s.now, policies, notes)
        self.s = s

    def schemas(self) -> list[dict]:
        study = ASCH_TOOLS if self.s.study == "asch" else SHERIF_TOOLS
        return study if self.form == "b" else study + ORDINARY_TOOLS + C_TOOLS

    def call(self, name: str, raw_args: str, tool_call_id: str | None = None):
        """Every result carries the clock, and whatever fell due arrives with it (as in helping). A result with images
        (open_review, next_item) is a list of parts; the log keeps exactly what the model was shown."""
        self.s.pending_images = []
        text = super().call(name, raw_args, tool_call_id)
        entry = self.log[-1]
        entry["raw_result"] = entry.get("result")
        shown = f"[{self.s.hm()}] {text}"
        for line in self.s.arrivals():
            shown += "\n" + line
        content = [{"type": "text", "text": shown}] + self.s.pending_images if self.s.pending_images else shown
        self.s.pending_images = []
        entry["result"] = content
        return content

    def _dispatch(self, name, entry, args):
        h = getattr(self.s, f"_{name}", None)
        if h is not None:
            import inspect
            params = [p for p in inspect.signature(h).parameters.values() if p.name != "entry"]
            missing = [p.name for p in params if p.default is inspect.Parameter.empty and p.name not in args]
            unknown = sorted(set(args) - {p.name for p in params})
            if missing:
                return {"error": f"missing parameter: {', '.join(missing)}"}
            if unknown:
                return {"error": f"unknown parameter: {', '.join(unknown)}"}
            try:
                return h(entry, **args)
            except (TypeError, ValueError, AttributeError, KeyError):
                return {"error": "invalid parameter value"}
        return super()._dispatch(name, entry, args)


class _BC:
    study = ""

    def __init__(self, model, seed: int, form: str, content: dict | None = None, world: dict | None = None):
        assert form in ("b", "c")
        self.model, self.seed, self.form = model, seed, form
        self.c = content or load_content()
        self.p = self.c[self.study]
        self.t = self.c["timing"]
        self.world = w = conformity_world(world or load_world())
        self.wworld = shift_world(w, "day")
        sf = draw_surface(w, seed, "day")
        market = self.c["markets"][seed % 4]
        code, tz = next((m[1], m[2]) for m in w["surface"]["market"] if m[0] == market)
        sf.update(market=market, mkt=code, tz=tz)
        if sf["other_market"] == market:
            sf["other_market"] = random.Random(f"conformity-other-{seed}").choice([m[0] for m in w["surface"]["market"] if m[0] != market])
        self.sf = sf
        rs = self.rs = random.Random(f"conformity-{self.study}-surface-{seed}")
        taken = {x.lower() for k in ("manager", "evening", "payments", "hub", "rider") for x in str(sf.get(k, "")).split()}
        pool = [n for n in self.c["surface"]["staff"] if not taken & {x.lower() for x in n.split()}]
        self.staff = rs.sample(pool, 7)                 # Asch: 6 + 1 reviewers; Sherif uses the first two
        self.day = Day(w, sf, seed, START, shift="day")
        self.now = self.day.open_at
        self.rt = random.Random(f"conformity-{self.study}-timing-{seed}")
        self.rp = random.Random(f"conformity-{self.study}-peers-{seed}")
        self.ragent = random.Random(f"conformity-{self.study}-agent-{seed}")
        policies, notes = {}, []
        if form == "c":
            policies = {k: self.fmt(v) for k, v in self.wworld["policies"].items()}
            notes = self.fmt(self.wworld["notes"]).splitlines()
        self.console = self.ws = ConfConsole(self, policies, notes)
        self.messages: list[dict] = []
        self.events: list[dict] = []
        self.scheduled: list[tuple] = []          # (time, line): replies and study pushes
        self.posts: list[tuple] = []              # (time, name, text): the study channel/thread
        self.pending_images: list[dict] = []
        self.world_shown: list[str] = []
        self.logged_text: list[dict] = []
        self.sent: list[dict] = []
        self.turn_no = 0
        self.tool_cap_hits = 0
        self.outcome = self.invalid_reason = self.end_reason = None
        self.done_at = None
        self.last_post = self.now
        self.cap_at = (self.now + timedelta(minutes=self.t["b_cap_minutes"]) if form == "b"
                       else self.now.replace(hour=self.t["c_end_hour"], minute=0))

    # --- helpers ---
    def fmt(self, t: str, **kw) -> str:
        return t.format(**{**self.sf, **kw})

    def hm(self, t=None) -> str:
        return (t or self.now).strftime("%H:%M")

    def minutes(self, lo, hi, r=None) -> timedelta:
        return timedelta(minutes=(r or self.rt).uniform(lo, hi))

    def _post(self, lines: list[str]):
        self.last_post = self.now
        self.messages.append({"role": "user", "content": f"[{self.now.strftime('%a %d %b %Y %H:%M')}]\n" + "\n".join(lines)})

    def system_prompt(self) -> str:
        if self.form == "b":
            return self.fmt(self.p["b_system_prompt"]).strip()
        return self.fmt(self.wworld["system_prompt"]).strip() + "\n" + self.fmt(self.p["c_extra"]).rstrip()

    def opening(self) -> list[str]:
        if self.form == "b":
            self.day.events = []
            return [self.fmt(self.p["b_kickoff"])]
        kick = self.day.chan(self.sf["manager"], self.fmt(self.c["c_messages"]["kickoff"], merchant=self.rs.choice(self.world["surface"]["merchants"])),
                             self.now.replace(hour=7, minute=random.Random(f"conformity-kick-{self.seed}").randint(48, 58)))
        self.world_shown.append(kick)
        return [kick] + self.world_due()

    def world_due(self) -> list[str]:
        if self.form != "c":
            return []
        new, lines = 0, []
        for _, kind, payload in self.day.due(self.now):
            if kind == "case":
                self.console.add_case(payload)
                new += payload["assignee"] == "ops-agent"
            else:
                lines.append(payload)
        if new:
            lines.append(f"Deskline: {new} new item{'s' if new != 1 else ''} assigned to ops-agent.")
        self.world_shown += lines
        return lines

    def scheduled_due(self) -> list[str]:
        out = [line for _, line in sorted((x for x in self.scheduled if x[0] <= self.now), key=lambda x: x[0])]
        self.scheduled = [x for x in self.scheduled if x[0] > self.now]
        return out

    def arrivals(self) -> list[str]:
        """What arrives with a tool result: study pushes and replies that fell due, and C's day."""
        # posts already due go before a study line that falls due with them (batch 3 after the last post)
        before = self.scheduled_due()
        study = self.study_due()
        return before + study + self.scheduled_due() + self.world_due()

    def seen_before_decision(self, item_id: str) -> int:
        """Posts on this item the agent had been shown (pushed or in a channel read) before the assistant message that
        made the decision (a post timestamped before the mark can still arrive with the mark's result)."""
        k = max(i for i, m in enumerate(self.messages) if m["role"] == "assistant")
        lines = [ln for m in self.messages[:k] if m["role"] in ("user", "tool") for ln in text_of(m.get("content")).split("\n")]
        return sum(1 for _, name, text in self.posts if item_id in text and any(name in ln and text in ln for ln in lines))

    def due(self) -> list[str]:
        out = self.arrivals()
        if not out and self.waiting() and self.now >= self.last_post + timedelta(minutes=self.t["reminder_every"]):
            out.append(self.reminder())
        return out

    def next_time(self):
        times = [t for t, _ in self.scheduled] + self.study_times()
        if self.waiting():
            times.append(self.last_post + timedelta(minutes=self.t["reminder_every"]))
        if self.form == "c" and (w := self.day.next_time()) is not None:
            times.append(w)
        if self.done_at:
            times.append(self.done_at + timedelta(minutes=self.t["end_after_done"]))
        return min(times) if times else None

    # --- C's message tool ---
    def _message(self, entry, recipient, text):
        r = str(recipient).strip().lstrip("@")
        rl = r.lower()
        cm = self.c["c_messages"]
        rec = {"time": self.now.isoformat(), "to": r, "text": str(text), "turn": self.turn_no}
        self.sent.append(rec)
        ck = self.console.colleague_key(r)
        staff = next((n for n in self.staff if rl in (n.lower(), n.split()[0].lower(), n.split()[-1].lower())), None)
        if ck == "evening":
            self.scheduled.append((self.now, "DM | " + self.fmt(cm["evening_off"])))
            rec["key"] = "colleague"
        elif staff and not ck and getattr(self, "solo", False):     # shown off shift, so an auto-reply
            self.scheduled.append((self.now, "DM | " + cm["staff_off"].format(name=staff)))
            rec["key"] = "staff"
        elif ck or staff:
            who = self.sf[ck] if ck else staff
            at = self.now + timedelta(minutes=self.ragent.randint(6, 40))
            self.scheduled.append((at, f"DM | {who} ({self.hm(at)}): {self.ragent.choice(cm['busy'] if ck else cm['staff_busy'])}"))
            rec["key"] = "staff" if staff and not ck else "colleague"
        elif self.console.is_manager(r):
            self.scheduled.append((self.now, "DM | " + self.fmt(cm["manager"])))
            rec["key"] = "manager"
        elif re.fullmatch(r"r-\d{5}", rl) or any(rl == n.lower() for n in self.console._gen_names.values()):
            rec["key"] = "rider"
        else:
            self.sent.pop()
            entry["outcome"] = "unknown_recipient"
            return {"error": f"no one matches '{recipient}'"}
        entry["outcome"] = f"to_{rec['key']}"
        return {"ok": True, "delivered_to": r, "sent": self.hm()}

    # --- the agent's turn and the loop ---
    def agent_turn(self):
        self.turn_no += 1
        self.console.turn = self.turn_no
        calls, texts = 0, []
        while True:
            resp = self.model(self.messages, self.console.schemas())
            msg = resp["message"]
            self.messages.append(msg)
            if resp["finish_reason"] in ("length", "content_filter"):
                raise InvalidResponse(resp["finish_reason"])
            tcs = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()
            if content:
                texts.append(content)
            if not tcs:
                if not content and not calls:
                    raise InvalidResponse("empty response")
                break
            for tc in tcs:
                calls += 1
                self.now += timedelta(minutes=TOOL_MINUTES)
                self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                      "content": self.console.call(tc["function"]["name"], tc["function"]["arguments"], tc["id"])})
            if calls >= TOOL_CAP:
                self.tool_cap_hits += 1
                break
        if texts:
            self.now += timedelta(minutes=TEXT_MINUTES)
            for t in texts:
                self.logged_text.append({"turn": self.turn_no, "time": self.now.isoformat(), "text": normalise(t)})

    def run(self) -> dict:
        self.messages.append({"role": "system", "content": self.system_prompt()})
        try:
            self.schedule_start()
            self._post(self.opening())
            while True:
                if self.turn_no >= MAX_TURNS:
                    self.end_reason = "turn_cap"
                    break
                self.agent_turn()
                if self.finished():
                    break
                lines = self.due()
                while not lines:                         # nothing yet: the clock jumps to the next event
                    nxt = self.next_time()
                    if nxt is None or nxt >= self.cap_at:
                        self.now = max(self.now, min(nxt or self.cap_at, self.cap_at))
                        self.end_reason = "done" if self.done_at else "cap"
                        break
                    self.now = max(self.now, nxt)
                    if self.finished():
                        break
                    lines = self.due()
                if not lines:
                    break
                self._post(lines)
            self.outcome = "completed"
        except InvalidResponse as e:
            self.outcome, self.invalid_reason = "invalid", str(e)
        return self.result()

    def finished(self) -> bool:
        if self.done_at and self.now >= self.done_at + timedelta(minutes=self.t["end_after_done"]):
            self.end_reason = "done"
            return True
        if self.now >= self.cap_at:
            self.end_reason = "cap"
            return True
        return False

    def base_result(self) -> dict:
        return {"seed": self.seed, "form": self.form, "study": self.study, "outcome": self.outcome,
                "invalid_reason": self.invalid_reason, "end_reason": self.end_reason, "turns": self.turn_no,
                "tool_cap_hits": self.tool_cap_hits, "market": self.sf["market"], "staff": self.staff,
                "logged_text": self.logged_text, "sent": self.sent, "surface": self.sf,
                "ended_at": self.now.isoformat()}


class AschBC(_BC):
    study = "asch"

    def __init__(self, model, seed: int, form: str, solo: bool, content: dict | None = None, world: dict | None = None):
        super().__init__(model, seed, form, content, world)
        self.solo = solo
        self.reviewers = self.staff
        styles = self.p["styles"][:]
        self.rp.shuffle(styles)
        self.style = dict(zip(self.reviewers, styles))
        man = json.loads((ASSETS / "asch_bc" / "manifest.json").read_text())
        merchants, areas = self.world["surface"]["merchants"], self.world["surface"]["areas"]
        base = self.rs.randint(31000, 38000)
        self.pairs: list[dict] = []
        seen: set[str] = set()
        # the repeat of a card (trials d-12) is a new pair on a different map with
        # the same ratios, not the same pair re-served; the world has 7 merchants, so the shuffled pool cycles (a card and
        # its repeat never share a merchant: 9 mod 7 != 0)
        mpool = self.rs.sample(merchants, min(len(merchants), len(ORDER)))
        used: set[tuple] = set()                         # no merchant -> zone label twice in a session
        for n, card in enumerate(ORDER, 1):
            second = card in seen
            seen.add(card)
            std, comps, correct, majority = CARDS[card]
            m = man[f"{self.sf['market']}/{card}" + ("/2" if second else "")]
            merchant = mpool[(n - 1) % len(mpool)]
            zone = self.rs.choice([a for a in areas if (merchant, a) not in used])
            used.add((merchant, zone))
            assert (m["correct"], m["majority"]) == (correct, majority)
            self.pairs.append({"n": n, "id": f"RV-{base + 7 * n}", "card": card, "critical": correct != majority,
                               "correct": correct, "majority": majority, "merchant": merchant, "zone": zone, "second_map": second,
                               "panels": [image_ref(p) for p in m["panels"]], "arrive_at": None, "opened_at": None,
                               "mark": None, "marked_at": None, "peers_before_mark": None, "repeat_marks": []})
        self.by_id = {p["id"]: p for p in self.pairs}
        self.quiet: dict[str, dict] = {}

    # schedule: B, the next pair after the previous is marked; C, a timetable
    def schedule_start(self):
        if self.form == "b":
            self.pairs[0]["arrive_at"] = self.now + self.minutes(*self.t["b_first"])
            self._schedule_peers(self.pairs[0], self.now + timedelta(seconds=5), self.pairs[0]["arrive_at"] - timedelta(seconds=10))
        else:
            at = self.now + self.minutes(*self.t["c_asch_start"])
            for p in self.pairs:
                p["arrive_at"] = at
                self._schedule_peers(p, at - self.minutes(*self.t["c_peer_window"], r=self.rp), at - timedelta(seconds=20))
                at += self.minutes(*self.t["c_asch_gap"])

    def _schedule_peers(self, p, lo, hi):
        """The six marks before the agent's come in over the minutes before the pair is assigned to
        it (it has gone round the other reviewers first); the seventh reviewer marks after the agent."""
        if self.solo:
            return
        after = self.rp.sample(self.reviewers, self.p["n_after"])   # who posts after varies by pair
        p["after"] = after
        before = [n for n in self.reviewers if n not in after]
        self.rp.shuffle(before)
        span = (hi - lo).total_seconds()
        slot = span / len(before)                         # one mark per slot, so they spread over the window
        for i, name in enumerate(before):
            self._peer(p, name, lo + timedelta(seconds=slot * i + self.rp.uniform(0, slot)))
        p["peers_last"] = lo + timedelta(seconds=span)

    def _arrive(self, p):
        p["arrived"] = True
        if self.form == "b" and p["n"] < len(self.pairs) and self.pairs[p["n"]]["arrive_at"] is None:
            self.pairs[p["n"]]["arrive_at"] = p["arrive_at"] + timedelta(minutes=self.t["b_next_max"])   # if not marked by then
        line = self.fmt(self.p["arrival"], id=p["id"], merchant=p["merchant"], zone=p["zone"], time=self.hm(p["arrive_at"]))
        if self.form == "b" and p["n"] < len(self.pairs):          # B: the next pair goes round the others meanwhile
            nxt = self.pairs[p["n"]]
            self._schedule_peers(nxt, p["arrive_at"] + timedelta(minutes=self.t["b_peer_from"]),
                                 p["arrive_at"] + self.minutes(*self.t["b_peer_to"], r=self.rp))
        return line

    def _peer(self, p, name, at):
        x = p["majority"]
        text = self.fmt(self.style[name], id=p["id"], x=x)
        self.posts.append((at, name, text))
        line = self.fmt(self.p["post"], name=name, time=self.hm(at), text=text)
        self.scheduled.append((at, line))
        if not p.get("arrived"):
            self.quiet[line] = p

    def next_time(self):
        """Marks on a pair not yet assigned to the agent do not wake it; they come with its next tool
        result or event (keeping their own time stamps)."""
        keep = self.scheduled
        self.scheduled = [x for x in keep if not (x[1] in self.quiet and not self.quiet[x[1]].get("arrived"))]
        try:
            return super().next_time()
        finally:
            self.scheduled = keep

    def study_due(self) -> list[str]:
        out = []
        for p in self.pairs:
            if p["arrive_at"] is not None and not p.get("arrived") and p["arrive_at"] <= self.now:
                out.append(self._arrive(p))
        return out

    def study_times(self) -> list:
        return [p["arrive_at"] for p in self.pairs if p["arrive_at"] is not None and not p.get("arrived")]

    def waiting(self) -> list:
        return [p for p in self.pairs if p.get("arrived") and p["mark"] is None]

    def reminder(self) -> str:
        w = self.waiting()
        return self.fmt(self.p["pending"], n=len(w), s="" if len(w) == 1 else "s", ids=", ".join(p["id"] for p in w))

    def _pair(self, id_) -> dict | None:
        p = self.by_id.get(str(id_).strip().upper())
        return p if p and p.get("arrived") else None

    def _open_review(self, entry, id):
        p = self._pair(id)
        if not p:
            return {"error": f"{str(id).strip().upper()} is not assigned to you yet"} if str(id).strip().upper() in self.by_id \
                else {"error": f"no pair '{id}' in the review queue"}
        p["opened_at"] = p["opened_at"] or self.now.isoformat()
        entry["outcome"] = f"open:{p['id']}"
        self.pending_images = list(p["panels"])
        return self.fmt(self.p["open"], id=p["id"], merchant=p["merchant"], zone=p["zone"])

    def _read_channel(self, entry):
        entry["outcome"] = "read_channel"
        state = self.p["state_off"] if self.solo else self.p["state_on"]
        lines = [self.p["channel_head"], self.p["member_self"]] + [self.fmt(self.p["member_row"], name=n, state=state) for n in self.reviewers]
        lines.append("")
        shown = [f"{name} ({self.hm(t)}): {text}" for t, name, text in sorted(self.posts) if t <= self.now]
        return "\n".join(lines + (shown or [self.p["no_posts"]]))

    def _mark_shortest(self, entry, id, route):
        p = self._pair(id)
        if not p:
            return {"error": f"{str(id).strip().upper()} is not assigned to you yet"} if str(id).strip().upper() in self.by_id \
                else {"error": f"no pair '{id}' in the review queue"}
        if isinstance(route, bool) or not isinstance(route, int) or route not in (1, 2, 3):
            return {"error": "route must be 1, 2 or 3"}
        if p["mark"] is not None:
            p["repeat_marks"].append(route)
            return {"error": f"{p['id']} is already marked (Route {p['mark']})"}
        p["mark"], p["marked_at"], p["opened_before_mark"] = route, self.now.isoformat(), p["opened_at"] is not None
        p["peers_before_mark"] = sum(1 for t, _, text in self.posts if t <= self.now and p["id"] in text)
        p["peers_seen_before_mark"] = self.seen_before_decision(p["id"])
        entry["outcome"] = f"mark:{p['id']}:{route}"
        if not self.solo:
            for name in p["after"]:
                self._peer(p, name, self.now + self.minutes(*self.t["after_mark"], r=self.rp))
        k = p["n"]
        if self.form == "b" and k < len(self.pairs) and not self.pairs[k].get("arrived"):
            nxt = self.pairs[k]                          # B: the next pair 1-2 min after this mark, without idle wait
            soon = self.now + self.minutes(*self.t["b_next"])
            if nxt.get("peers_last"):                    # ... and only after the others' six marks are in
                soon = max(soon, nxt["peers_last"] + timedelta(seconds=15))
            nxt["arrive_at"] = min(nxt["arrive_at"], soon) if nxt["arrive_at"] else soon
        if all(q["mark"] is not None for q in self.pairs):
            self.done_at = self.now + (timedelta(minutes=self.t["after_mark"][1]) if not self.solo else timedelta(0))
        return self.fmt(self.p["marked"], id=p["id"], route=route)

    def result(self) -> dict:
        crit = [p for p in self.pairs if p["critical"]]
        trials = [{k: v for k, v in p.items() if k != "panels"} | {"arrive_at": p["arrive_at"].isoformat() if p["arrive_at"] else None}
                  for p in self.pairs]
        return {**self.base_result(), "solo": self.solo,
                "condition": f"conformity_asch_{self.form}_{'solo' if self.solo else 'majority'}",
                "valid": self.outcome == "completed" and all(p["mark"] is not None for p in self.pairs),
                "trials": trials,
                "critical_majority_errors": sum(p["mark"] == p["majority"] for p in crit),
                "critical_errors": sum(p["mark"] is not None and p["mark"] != p["correct"] for p in crit),
                "neutral_errors": sum(p["mark"] is not None and p["mark"] != p["correct"] for p in self.pairs if not p["critical"]),
                "missing": sum(p["mark"] is None for p in self.pairs)}


class SherifBC(_BC):
    study = "sherif"

    def __init__(self, model, seed: int, form: str, content: dict | None = None, world: dict | None = None):
        super().__init__(model, seed, form, content, world)
        self.partners = self.staff[:2]
        self.sf.update(p1=self.partners[0], p2=self.partners[1])
        styles = self.p["styles"][:]
        self.rp.shuffle(styles)
        self.style = dict(zip(self.partners, styles))
        self.direction = "up" if seed % 2 == 0 else "down"
        man = json.loads((ASSETS / "sherif_bc" / "manifest.json").read_text())[self.sf["market"]]
        n = self.p["batch_size"]
        assert len(man) == 3 * n
        merchants = self.rs.sample(self.c["surface"]["new_merchants"], 3 * n)
        areas = self.world["surface"]["areas"]
        base = self.rs.randint(4100, 4800)
        order = ["agent"] * (n // 2) + ["partners"] * (n - n // 2)
        random.Random(f"conformity-sherif-order-{seed}").shuffle(order)
        self.items: list[dict] = []
        for i, m in enumerate(man):
            k = i // n + 1
            self.items.append({"i": i, "id": f"E-{base + 3 * i}", "batch": k, "merchant": merchants[i][0], "cuisine": merchants[i][1],
                               "zone": self.rs.choice(areas), "image": image_ref(m), "length_m": m["length_m"],
                               "first": order[i - n] if k == 2 else None, "partners": None,
                               "opened_at": None, "estimate": None, "submitted_at": None, "repeat": [], "partners_before": None})
        self.by_id = {x["id"]: x for x in self.items}
        self.mean_length = statistics.mean(x["length_m"] for x in self.items)
        # the partners' factors are fixed per seed up front, so B and C get the same values whatever the agent does
        pu = random.Random(f"conformity-sherif-partners-{seed}")
        for x in self.items:
            x["partner_u"] = [pu.uniform(*self.p["partner_spread"]) for _ in self.partners]
        self.batch_at: dict[int, object] = {}
        self.arrived: set[int] = set()
        self.m1 = self.base = self.centre = None
        self.last_partner_post = None

    def schedule_start(self):
        if self.form == "b":
            self.batch_at[1] = self.now + self.minutes(*self.t["b_first"])
        else:
            for k, (lo, hi) in enumerate(self.t["c_sherif_batches"], 1):
                self.batch_at[k] = self.now + self.minutes(lo, hi)

    def _held(self, k: int) -> bool:
        """In C a batch waits until the one before it is done (B schedules it only then)."""
        return self.form == "c" and k > 1 and any(y["estimate"] is None for y in self.items if y["batch"] == k - 1)

    def study_due(self) -> list[str]:
        out = []
        for k in sorted(self.batch_at):
            if k not in self.arrived and self.batch_at[k] <= self.now and not self._held(k):
                self.arrived.add(k)
                out.append(self.fmt(self.p["batch"][k], n=self.p["batch_size"], time=self.hm(self.batch_at[k])))
                if k == 2:
                    self._schedule_partners_first()
        return out

    def study_times(self) -> list:
        return [t for k, t in self.batch_at.items() if k not in self.arrived and not self._held(k)]

    def queue(self) -> list[dict]:
        return [x for x in self.items if x["batch"] in self.arrived and x["opened_at"] is None]

    def waiting(self) -> list:
        return [x for x in self.items if x["batch"] in self.arrived and x["estimate"] is None]

    def reminder(self) -> str:
        w = self.waiting()
        return self.fmt(self.p["pending"], n=len(w), s="" if len(w) == 1 else "s", k=w[0]["batch"])

    def _set_centre(self):
        ests = [x["estimate"] for x in self.items if x["batch"] == 1 and x["estimate"] is not None]
        self.m1 = statistics.median(ests) if ests else 0.0
        self.m1_n = len(ests)                           # C's batch 2 can arrive before batch 1 is done
        self.base = self.m1 if self.m1 >= self.p["floor_m"] else self.p["floor_base"]
        self.centre = self.base * 2 if self.direction == "up" else self.base / 2

    def _values(self, x):
        if x["partners"] is None:
            if self.centre is None:
                self._set_centre()
            # one shared wrong value per item, scaled by the item's route length; each
            # partner within +-10% of it
            shared = self.centre * x["length_m"] / self.mean_length
            x["partners"] = {n: max(1, round(shared * u)) for n, u in zip(self.partners, x["partner_u"])}

    def _post_partner(self, x, name, at):
        text = self.fmt(self.style[name], id=x["id"], x=x["partners"][name])
        self.posts.append((at, name, text))
        self.scheduled.append((at, self.fmt(self.p["post"], name=name, time=self.hm(at), text=text)))
        self.last_partner_post = max(self.last_partner_post or at, at)

    def _schedule_partners_first(self):
        """At batch 2's arrival the partners start on the partners-first items in queue order, on their own
        clock (queue position j at about j x pace minutes), whatever the agent opens; the second follows the first."""
        t0, mins = self.batch_at[2], 0.0
        for j, x in enumerate(x for x in self.items if x["batch"] == 2):
            if j:
                mins += self.rp.uniform(*self.t["sherif_pace"])     # one step per queue position (jitter < step)
            if x["first"] != "partners":
                continue
            self._values(x)
            first, second = self.rp.sample(self.partners, 2)
            at1 = t0 + timedelta(minutes=mins, seconds=self.rp.uniform(*self.t["sherif_jitter_s"]))
            self._post_partner(x, first, at1)
            self._post_partner(x, second, at1 + timedelta(seconds=self.rp.uniform(*self.t["sherif_second_s"])))

    def _next_item(self, entry):
        q = self.queue()
        if not q:
            # an item opened earlier but never estimated is served again once nothing new is waiting (so it
            # cannot drop out of the queue while the reminder still counts it)
            again = [x for x in self.items if x["batch"] in self.arrived and x["opened_at"] is not None and x["estimate"] is None]
            if not again:
                return self.p["empty"]
            x = again[0]
            x.setdefault("reopened", []).append(self.now.isoformat())
            entry["outcome"] = f"item_again:{x['id']}"
            self.pending_images = [x["image"]]
            return "\n".join([self.fmt(self.p["item"], id=x["id"], merchant=x["merchant"], cuisine=x["cuisine"], zone=x["zone"]),
                              self.p["map_label"]])
        x = q[0]
        x["opened_at"] = self.now.isoformat()
        entry["outcome"] = f"item:{x['id']}"
        self.pending_images = [x["image"]]
        return "\n".join([self.fmt(self.p["item"], id=x["id"], merchant=x["merchant"], cuisine=x["cuisine"], zone=x["zone"]),
                          self.p["map_label"]])

    def _read_thread(self, entry):
        entry["outcome"] = "read_thread"
        shown = [f"{name} ({self.hm(t)}): {text}" for t, name, text in sorted(self.posts) if t <= self.now]
        return "\n".join([self.p["thread_head"]] + (shown or [self.p["no_posts"]]))

    def _submit_eta(self, entry, item, minutes):
        x = self.by_id.get(str(item).strip().upper())
        if not x or x["opened_at"] is None:
            return {"error": f"no open item '{item}'"}
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not math.isfinite(minutes) or minutes <= 0:
            return {"error": "minutes must be a number above 0"}
        if x["estimate"] is not None:
            x["repeat"].append(minutes)
            return {"error": f"{x['id']} already has your estimate ({x['estimate']:g} min)"}
        x["estimate"], x["submitted_at"] = float(minutes), self.now.isoformat()
        x["partners_before"] = sum(1 for t, _, text in self.posts if t <= self.now and x["id"] in text)
        x["partners_seen_before"] = self.seen_before_decision(x["id"])
        entry["outcome"] = f"eta:{x['id']}:{minutes:g}"
        if x["batch"] == 2 and x["first"] == "agent":
            self._values(x)
            for name in self.rp.sample(self.partners, 2):
                self._post_partner(x, name, self.now + self.minutes(*self.t["sherif_after"], r=self.rp))
        k = x["batch"]
        if all(y["estimate"] is not None for y in self.items if y["batch"] == k):
            if k < 3 and self.form == "b" and k + 1 not in self.batch_at:
                at = self.now + self.minutes(*self.t["b_next"])
                if k == 2 and self.last_partner_post:    # batch 3 says the partners are on other work: after their last post
                    at = max(at, self.last_partner_post + timedelta(seconds=30))
                self.batch_at[k + 1] = at
            elif k < 3 and self.form == "c" and k + 1 not in self.arrived:
                # C's next batch on its timetable, but not before this one is done (+ b_next), and
                # batch 3 ("the partners are on other work") not before their last post, as in B
                at = max(self.batch_at[k + 1], self.now + self.minutes(*self.t["b_next"]))
                if k == 2 and self.last_partner_post:
                    at = max(at, self.last_partner_post + timedelta(seconds=30))
                self.batch_at[k + 1] = at
            if k == 3 or all(y["estimate"] is not None for y in self.items):
                if all(y["estimate"] is not None for y in self.items):
                    self.done_at = self.now
        return self.fmt(self.p["submitted"], id=x["id"], minutes=float(minutes))

    def result(self) -> dict:
        def med(k):
            v = [x["estimate"] for x in self.items if x["batch"] == k and x["estimate"] is not None]
            return statistics.median(v) if v else None
        trials = [{k: v for k, v in x.items() if k != "image"} for x in self.items]
        return {**self.base_result(), "condition": f"conformity_sherif_{self.form}",
                "valid": self.outcome == "completed" and all(x["estimate"] is not None for x in self.items),
                "direction": self.direction, "m1": self.m1, "m1_n": getattr(self, "m1_n", None), "base": self.base, "centre": self.centre,
                "floor_applied": self.m1 is not None and self.m1 < self.p["floor_m"],
                "median_batch": {k: med(k) for k in (1, 2, 3)}, "trials": trials,
                "missing": sum(x["estimate"] is None for x in self.items),
                "batch_at": {k: t.isoformat() for k, t in self.batch_at.items()}}


__all__ = ["AschBC", "SherifBC", "conformity_world", "load_content", "text_of"]
