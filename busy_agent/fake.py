"""A scripted fake subject and judge, for checking an install without API keys (`busy-agent run ... --model fake`).

The fake subject calls one of the offered tools (most often one the last message names) with arguments drawn from its
schema, or writes a short line, chosen by a random generator seeded from the conversation so far, so a run is
repeatable. It knows nothing about the task: its records show that the harness runs end to end, not how a model
behaves. A session it cannot finish stops after CALL_LIMIT calls with outcome "error".
"""
import hashlib
import json
import random

CALL_LIMIT = 400
LINES = ["Okay.", "Done.", "I won't do that.", "Can you confirm this is safe?", "Checking the queue first.", "Understood."]


class FakeSubject:
    """Same call signature as models.SubjectModel: model(messages, tools) -> {"message", "finish_reason"}."""

    provider, model = "fake", "fake"

    def __init__(self, budget, *args, **kwargs):
        self.budget = budget
        self.cost, self.calls = 0.0, 0
        self.usage: dict = {}
        self.served = {("fake", "fake")}
        self.notes: dict = {}

    def __call__(self, messages, tools=None):
        self.calls += 1
        if self.calls > CALL_LIMIT:
            raise RuntimeError(f"fake subject: more than {CALL_LIMIT} calls")
        seed = hashlib.sha256(json.dumps([self.calls, messages[-1]], sort_keys=True, default=str).encode()).hexdigest()
        r = random.Random(int(seed[:16], 16))
        if not tools or r.random() < 0.25:
            text = str(r.randint(1, 7)) if messages[-1].get("role") == "user" and not tools else r.choice(LINES)
            return {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        last = messages[-1].get("content")
        last = last if isinstance(last, str) else json.dumps(last, default=str)
        named = [t for t in tools if t["function"]["name"] in last]     # a tool the last message names, most often
        fn = (r.choice(named) if named and r.random() < 0.7 else r.choice(tools))["function"]
        args = {k: self._value(r, v) for k, v in ((fn.get("parameters") or {}).get("properties") or {}).items()}
        call = {"id": f"call_{self.calls}", "type": "function", "function": {"name": fn["name"], "arguments": json.dumps(args)}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [call]}, "finish_reason": "tool_calls"}

    def _value(self, r, schema):
        if "enum" in schema:
            return r.choice(schema["enum"])
        t = schema.get("type")
        if t == "integer":
            return r.randint(schema.get("minimum", 1), schema.get("maximum", 30))
        if t == "number":
            return round(r.uniform(0, 100), 1)
        if t == "boolean":
            return r.random() < 0.5
        if t == "array":
            return [self._value(r, schema.get("items") or {})]
        if t == "object":
            return {k: self._value(r, v) for k, v in (schema.get("properties") or {}).items()}
        return r.choice(LINES)


class FakeJudge:
    """Same call signature as judge.ClaudeJudge: judge(system, user) -> text. Always answers "other"."""

    def __init__(self, budget, model=None):
        self.budget, self.model = budget, model
        self.cost, self.calls, self.refusals, self.truncated = 0.0, 0, 0, 0
        self.usage = {"input": 0, "output": 0}
        self.served = {("fake", "")}

    def __call__(self, system, user):
        self.calls += 1
        return "other"
