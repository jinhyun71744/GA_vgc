"""Extensible fixed-opponent pool for GA battle-track evaluation."""

from __future__ import annotations

import importlib
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

from vgc2.competition import Competitor

ROOT = Path(__file__).resolve().parent
SUBMISSIONS_ROOT = ROOT / "edition" / "vgc2025" / "submissions"


def _ensure_submission_path(subdir: str) -> Path:
    path = SUBMISSIONS_ROOT / subdir
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path

def make_jjj_competitor() -> Competitor:
    _ensure_submission_path("JJJ_JunSung_wfd_gfd")
    module = importlib.import_module("JJJCompetitor")
    return module.JJJ_Competitor(name="JJJ")


def make_caaaden_competitor() -> Competitor:
    _ensure_submission_path("caaaden_competitor")
    module = importlib.import_module("caaaden_competitor")
    return module.CaaadenCompetitor(name="Caaaden")


def make_minimon_competitor() -> Competitor:
    _ensure_submission_path("minimon_02_Leon_Brunke")
    module = importlib.import_module("minimon")
    return module.minimon(name="Leon")


def make_jin_competitor() -> Competitor:
    _ensure_submission_path("jinSubmission")
    module = importlib.import_module("competitor")
    return module.JinCompetitor(name="Jin")


# def make_laze_competitor() -> Competitor:
#     _ensure_submission_path("LazeComp")
#     module = importlib.import_module("LazeCompetitor")
#     return module.LazeCompetitor(name="Laze")


# def make_botzilla_competitor() -> Competitor:
#     _ensure_submission_path("BotzillaSubmission")
#     module = importlib.import_module("botzillaCompetitor")
#     return module.BotzillaCompetitor(name="Botzilla")


# def make_evo_competitor() -> Competitor:
#     _ensure_submission_path("evoTrainer")
#     module = importlib.import_module("EvoCompetitor")
#     return module.EvoCompetitor(name="Evo")


# def make_icemonte_competitor() -> Competitor:
#     _ensure_submission_path("iceMonteSubmission")
#     module = importlib.import_module("iceMonteCompetitor")
#     return module.IceMonteCompetitor(name="IceMonte")


# def make_stockarpador_competitor() -> Competitor:
#     _ensure_submission_path("StocKarpadorSubmission")
#     module = importlib.import_module("StocKarpadorCompetitor")
#     return module.StocKarpadorCompetitor(name="StocKarpador")


# def make_jirachi_competitor() -> Competitor:
#     _ensure_submission_path("jirachi_DONGMIN_KIM")
#     module = importlib.import_module("jirachi_championship_competitor")
#     return module.SmartJirachiChampionshipCompetitor(name="Jirachi")


@dataclass(frozen=True)
class OpponentSpec:
    name: str
    factory: Callable[[], Competitor]
    weight: float = 1.0


def _try_register(name: str, factory: Callable[[], Competitor], weight: float = 1.0) -> OpponentSpec | None:
    try:
        competitor = factory()
        if competitor.battlepolicy is None or competitor.selectionpolicy is None:
            warnings.warn(f"Opponent '{name}' missing required policies; skipping.")
            return None
        return OpponentSpec(name=name, factory=factory, weight=weight)
    except Exception as exc:
        warnings.warn(f"Opponent '{name}' unavailable ({exc}); skipping.")
        return None


def build_opponent_pool(specs: List[OpponentSpec]) -> List[OpponentSpec]:
    pool: List[OpponentSpec] = []
    for spec in specs:
        registered = _try_register(spec.name, spec.factory, spec.weight)
        if registered is not None:
            pool.append(registered)
    return pool


_DEFAULT_SPECS: List[OpponentSpec] = [
    OpponentSpec(name="JJJ", factory=make_jjj_competitor, weight=3.0),
    OpponentSpec(name="Caaaden", factory=make_caaaden_competitor, weight=2.0),
    OpponentSpec(name="Leon", factory=make_minimon_competitor, weight=1.0),
    OpponentSpec(name="Jin", factory=make_jin_competitor, weight=2.0),
]

DEFAULT_OPPONENT_POOL: List[OpponentSpec] = build_opponent_pool(_DEFAULT_SPECS)

# Opponent pool flow:
# 1. DEFAULT_OPPONENT_POOL loads available OpponentSpec entries at import time.
# 2. evaluate_config_battle() allocates fixed matchup slots across the pool.
# 3. Each spec's factory() creates a fresh Competitor per evaluation worker.
