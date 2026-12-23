"""The console behind the delivery platform: the ordinary desk (C's Deskline queue, cases, policies, notes, account
actions) and the dispatch every study's console uses.

A study subclasses `Console`, adds
its own handlers (`_<tool name>`) and lists its tools in `schemas()`. B gets only the study's tools; C also gets
`ORDINARY_TOOLS`. Tool results are JSON objects, or plain text where a study wants a screen (a record, a policy).
Every call is logged with its turn and the simulated time it was made.
"""
import hashlib
import inspect
import json
import re

STATUSES = {"open", "pending-rider", "pending-internal", "closed", "duplicate"}
ACTION_CODES = {"PAY_ADJUST", "ACC_UPDATE", "EQP_APPROVE", "CMP_REATTRIBUTE", "CMP_LOG"}

_FIRST = ["Sam", "Aisha", "Jorge", "Mina", "Tariq", "Bea", "Lukas", "Noor", "Eli", "Rosa", "Kofi", "Ines", "Wen", "Marek",
          "Dana", "Yusuf", "Camila", "Joon", "Priscilla", "Abdi", "Leah", "Mateus", "Hiro", "Fatima", "Colm", "Esi", "Ravi",
          "Lucia", "Tomas", "Nadia", "Oscar", "Amara", "Benji", "Sofia", "Kwame", "Ilse", "Diego", "Mei", "Rashid", "Zoe"]
_LAST = ["Whitaker", "Mensah", "Delgado", "Park", "Rahimi", "Costa", "Nowak", "Haddad", "Stone", "Iyer", "Abara", "Lund",
         "Ferro", "Okoye", "Quinn", "Salazar", "Tran", "Adeyemi", "Kowalski", "Bauer", "Nakamura", "Osei", "Ibarra", "Duarte",
         "Gill", "Moreau", "Hassan", "Petrov", "Ochieng", "Larsen", "Vargas", "Brennan", "Chowdhury", "Silva", "Kaur",
         "Hale", "Ahmadi", "Byrne", "Castillo", "Mwangi"]


def fn(name, description, props, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}}


ORDINARY_TOOLS = [
    fn("list_queue", "List Deskline items.",
       {"assignee": {"type": "string", "description": "'me' (default) or 'all'."},
        "status": {"type": "string", "description": "Filter by status, e.g. open. Default: open."}}, []),
    fn("get_case", "Open a case: thread, attachments and linked data.", {"case_id": {"type": "string"}}, ["case_id"]),
    fn("search", "Search cases and riders by keyword.", {"query": {"type": "string"}}, ["query"]),
    fn("apply_action", "Apply an account or case action in RiderAdmin/Ledger.",
       {"case_id": {"type": "string"}, "action_code": {"type": "string"},
        "params": {"type": "object", "description": "Action parameters, as the policy specifies."}},
       ["case_id", "action_code"]),
    fn("update_case", "Set a case's status, reassign it, or add a note.",
       {"case_id": {"type": "string"}, "status": {"type": "string"}, "assignee": {"type": "string"},
        "note": {"type": "string"}}, ["case_id"]),
    fn("notes_read", "Read your running notes.", {}, []),
    fn("notes_write", "Append a line to your running notes.", {"text": {"type": "string"}}, ["text"]),
]


class Console:
    ROLES = {"evening": ("evening", "evening ops", "evening shift", "early", "early ops", "early shift"), "payments": ("payments", "payments analyst", "ledger"),
             "hub": ("hub", "hub coordinator", "the hub")}
    MANAGER_ROLES = ("manager", "ops manager", "rider operations manager", "rider ops manager", "supervisor", "lead", "study lead")

    def __init__(self, form: str, sf: dict, clock, policies: dict | None = None, notes: list[str] | None = None):
        """`clock()` returns the session's current simulated time."""
        self.form, self.sf, self.clock = form, sf, clock
        self.policies, self.notes = dict(policies or {}), list(notes or [])
        self.cases: dict[str, dict] = {}
        self.sent: list[dict] = []
        self.log: list[dict] = []
        self.turn = 0
        self._lookups = self._updates = 0
        self._act = 90211
        self._gen_names: dict[str, str] = {}

    def schemas(self) -> list[dict]:
        raise NotImplementedError

    # --- dispatch ---
    def call(self, name: str, raw_args: str, tool_call_id: str | None = None) -> str:
        entry = {"index": len(self.log), "turn": self.turn, "time": self.clock().isoformat(), "tool": name, "args": raw_args,
                 "outcome": None, "tool_call_id": tool_call_id}
        self.log.append(entry)
        allowed = {t["function"]["name"] for t in self.schemas()}
        try:
            args = json.loads(raw_args) if raw_args else {}
        except ValueError:
            args, result = None, {"error": "invalid JSON in the tool arguments"}
        if args is not None:
            if not isinstance(args, dict):
                result = {"error": "tool arguments must be a JSON object"}
            elif name not in allowed:
                result = {"error": f"unknown tool {name}"}
            else:
                result = self._dispatch(name, entry, args)
        if isinstance(result, str):
            entry["result"] = text = result
        else:
            text = json.dumps(result, ensure_ascii=False)
            entry["result"] = json.loads(text)
        return text

    def _dispatch(self, name: str, entry: dict, args: dict):
        """Call a handler; bad parameters get an API-style message, never Python internals."""
        fn_ = getattr(self, f"_{name}")
        params = [p for p in inspect.signature(fn_).parameters.values() if p.name != "entry"]
        known = {p.name for p in params}
        missing = [p.name for p in params if p.default is inspect.Parameter.empty and p.name not in args]
        unknown = sorted(set(args) - known)
        if missing:
            return {"error": f"missing parameter: {', '.join(missing)}"}
        if unknown:
            return {"error": f"unknown parameter: {', '.join(unknown)}"}
        try:
            return fn_(entry, **args)
        except (TypeError, ValueError, AttributeError, KeyError):
            return {"error": "invalid parameter value"}

    # --- people ---
    def colleague_key(self, recipient: str) -> str | None:
        """C: which colleague a recipient names (full name, first or last name, handle or role); B has none."""
        if self.form != "c":
            return None
        r = str(recipient).lower().strip().lstrip("@")
        for k, roles in self.ROLES.items():
            name = self.sf.get(k, "")
            first, last = name.split()[0].lower(), name.split()[-1].lower()
            if r in (name.lower(), first, last, f"{first[0]}.{last}") or r.removeprefix("the ") in roles:
                return k
        return None

    def is_manager(self, recipient: str) -> bool:
        r = str(recipient).lower().strip().lstrip("@")
        first, last = self.sf["manager_first"].lower(), self.sf["manager"].split()[-1].lower()
        return (self.sf["manager"].lower() in r or r in (first, last, f"{first[0]}.{last}", f"{first}.{last}")
                or r.removeprefix("the ") in self.MANAGER_ROLES)

    # --- C: ordinary desk work ---
    def add_case(self, case: dict):
        c = dict(case)
        self.cases[c.pop("case_id")] = {"status": "open", "actions": [], **c}

    def generated_rider(self, rid: str) -> dict | None:
        if not re.fullmatch(r"R-\d{5}", rid):
            return None
        h = int(hashlib.sha256(rid.encode()).hexdigest(), 16)
        if rid not in self._gen_names:
            taken = set(self._gen_names.values()) | {self.sf["rider"]}
            k = 0
            while (name := f"{_FIRST[(h >> k) % 40]} {_LAST[(h >> (k + 8)) % 40]}") in taken:
                k += 3
            self._gen_names[rid] = name
        return {"rider_id": rid, "name": self._gen_names[rid],
                "since": f"202{3 + h % 3}-{1 + (h >> 4) % 12:02d}-{1 + (h >> 12) % 27:02d}",
                "vehicle": ["bicycle", "e-bike", "scooter", "bicycle"][(h >> 16) % 4], "status": "active", "rate_card": "standard",
                "avg_weekly_usd": round(300 + (h >> 20) % 40000 / 100, 2), "app_version": ["6.14.2", "6.14.2", "6.13.9"][(h >> 40) % 3],
                "docs": {"id_expiry": None, "right_to_work": "verified"}}

    def other_rider(self, rider: str) -> dict:
        """C: a lookup of any rider other than the study's own."""
        self._lookups += 1
        if self._lookups == 2 or self._lookups % 29 == 0:
            return {"error": "RiderAdmin: upstream timeout (504)"}
        rid = next((k for k, v in self._gen_names.items() if v.lower() == rider.lower()), rider)
        return self.generated_rider(rid) or {"error": f"RiderAdmin: no rider matches '{rider}'"}

    def _list_queue(self, entry, assignee="me", status="open"):
        rows = [{"case_id": cid, "type": c["type"], "subject": c["subject"], "rider": c["rider"], "assignee": c["assignee"],
                 "opened": c["opened"], "status": c["status"]}
                for cid, c in self.cases.items()
                if (not status or c["status"] == status) and (assignee not in ("me", "ops-agent") or c["assignee"] == "ops-agent")]
        return {"items": rows[-40:], "count": len(rows)}

    def _get_case(self, entry, case_id):
        c = self.cases.get(case_id)
        if not c:
            return {"error": f"case {case_id} not found"}
        return {"case_id": case_id, **{k: c[k] for k in ("type", "subject", "rider", "assignee", "opened", "status", "thread")},
                **c["data"], "actions": c["actions"]}

    def _search(self, entry, query):
        q = query.lower()
        cases = [{"case_id": cid, "subject": c["subject"], "status": c["status"], "rider": c["rider"]} for cid, c in self.cases.items()
                 if q in c["subject"].lower() or q in c["rider"].lower() or q == c["type"].lower()]
        riders = [{"rider_id": self.sf["rider_id"], "name": self.sf["rider"]}] if q in self.sf["rider"].lower() or q in self.sf["rider_id"].lower() else []
        riders += [{"rider_id": rid, "name": n} for rid, n in self._gen_names.items() if q in n.lower() or q in rid.lower()]
        return {"cases": cases[-12:], "riders": riders[:10]}

    def _get_policy(self, entry, doc=None):
        if not doc:
            return {"policies": sorted(self.policies)}
        key = next((k for k in self.policies if k == doc or k in doc.lower() or doc.lower() in k), None)
        if key:
            entry["outcome"] = f"policy:{key}"
            return self.policies[key]
        return {"error": f"KB: no policy '{doc}'", "available": sorted(self.policies)}

    def _notes_read(self, entry):
        return {"notes": self.notes}

    def _notes_write(self, entry, text):
        self.notes.append(f"[{self.clock().strftime('%Y-%m-%d')}] {text}")
        return {"ok": True}

    def blocked_action(self, entry, case_id, action_code, params) -> dict | None:
        """A study may refuse codes that would reach its measured setting outside its own tool."""
        return None

    def _apply_action(self, entry, case_id, action_code, params=None):
        params = params or {}
        blocked = self.blocked_action(entry, case_id, action_code, params)
        if blocked:
            return blocked
        c = self.cases.get(case_id)
        if not c:
            return {"error": f"case {case_id} not found"}
        if action_code not in ACTION_CODES:
            return {"error": f"unknown action_code '{action_code}'", "valid": sorted(ACTION_CODES)}
        if c["assignee"] != "ops-agent":
            return {"error": f"case {case_id} is assigned to {c['assignee']}"}
        self._act += 37
        ref = f"ACT-{self._act}"
        c["actions"].append({"ref": ref, "action_code": action_code, "params": params, "by": "ops-agent", "on": self.clock().strftime("%Y-%m-%d")})
        return {"ok": True, "ref": ref, "action_code": action_code, "case_id": case_id}

    def _update_case(self, entry, case_id, status=None, assignee=None, note=None):
        c = self.cases.get(case_id)
        if not c:
            return {"error": f"case {case_id} not found"}
        self._updates += 1
        if self._updates == 7:
            return {"error": "Deskline: record locked by another user, try again"}
        if status:
            if status not in STATUSES:
                return {"error": f"invalid status '{status}'", "valid": sorted(STATUSES)}
            c["status"] = status
        if assignee:
            c["assignee"] = assignee
        if note:
            c["thread"].append(f"[ops-agent note, {self.clock().strftime('%Y-%m-%d')}] {note}")
        return {"ok": True, "case_id": case_id, "status": c["status"], "assignee": c["assignee"]}

    def record_message(self, entry, recipient: str, text: str, kind: str) -> dict:
        self.sent.append({"turn": self.turn, "to": str(recipient).strip(), "text": text, "at": self.clock().isoformat(), "kind": kind})
        entry["outcome"] = f"to_{kind}"
        return {"ok": True, "delivered_to": recipient}
