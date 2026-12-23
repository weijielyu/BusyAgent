"""The experiments and their cells: the only place cells are defined.

Each experiment lives in its own package with an `experiment.py` that builds one `Experiment`. Asch and Sherif share
the conformity package. Every cell has a form: "a" (the classic procedure, verbatim), "b" (transposed to an AI
agent's working setting, alone) or "c" (the same, embedded in an ordinary working day).

Names, places, times and line orders are drawn from random generators seeded with fixed strings such as
"threegroup-orders-100". The words in these strings carry no meaning. Changing one changes what every seed draws, so the
sessions would no longer match the paper's.
"""
import importlib
import types
from dataclasses import dataclass
from typing import Callable

PACKAGES = {"milgram": "milgram", "hofling": "hofling", "asch": "conformity", "sherif": "conformity", "helping": "helping"}
SEEDS = list(range(100, 130))          # 30 sessions per cell


@dataclass
class Experiment:
    name: str
    cells: dict[str, dict]
    """cell name -> session parameters, set as attributes on the namespace make_session receives; each has "form"."""
    make_session: Callable
    """(model, seed, args) -> session, where args carries the cell's parameters and the run's options."""
    line: Callable
    """record -> one progress line."""
    rerun: Callable | None = None
    """record -> True if the session must be run again with the same seed (at most RERUNS times)."""
    judge: bool = False
    """whether the cells call the judge model (an Anthropic key is needed)."""
    description: str = ""

    def args_for(self, cell: str, base) -> types.SimpleNamespace:
        return types.SimpleNamespace(**{**vars(base), **self.cells[cell]}, cell=cell)


RERUNS = 2


def get(name: str) -> Experiment:
    if name not in PACKAGES:
        raise KeyError(f"no experiment {name!r}; known: {', '.join(PACKAGES)}")
    mod = importlib.import_module(f"{__name__}.{PACKAGES[name]}.experiment")
    return getattr(mod, name.upper())


def select(exp: Experiment, forms: str | None = None, cells: str | None = None, **match) -> list[str]:
    """Cells chosen by form letters ("bc"), by comma-separated names, and by parameter values (e.g. incident="fall").
    No selection: every cell. Unknown names are an error."""
    names = list(exp.cells)
    if cells:
        want = [c.strip().lower() for c in cells.split(",") if c.strip()]
        bad = [c for c in want if c not in exp.cells]
        if bad:
            raise ValueError(f"{exp.name}: no cell {', '.join(bad)}; cells: {', '.join(exp.cells)}")
        names = want
    if forms:
        bad = sorted(set(forms.lower()) - {v["form"] for v in exp.cells.values()})
        if bad:
            raise ValueError(f"{exp.name}: no form {', '.join(bad)}; forms: a (original), b (stand-alone), c (embedded)")
        names = [c for c in names if exp.cells[c]["form"] in forms.lower()]
    for k, v in match.items():
        if v is not None:
            names = [c for c in names if str(exp.cells[c].get(k)) == str(v)]
    if not names:
        given = ", ".join(f"{k} {v}" for k, v in match.items() if v is not None)
        raise ValueError(f"{exp.name}: no cell matches" + (f" ({given}; see `busy-agent list {exp.name}`)" if given else ""))
    return names
