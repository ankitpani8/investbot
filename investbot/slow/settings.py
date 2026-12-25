"""
The settings of the monthly sleeve that may be tuned. ``DEFAULTS`` are the pre-registered values;
``config/sleeve.yaml`` overrides them (``INVESTBOT_SLEEVE=<file>`` picks another file, to try things out).

Read once at start-up. A misspelt name or a wrong type stops the program: a setting that is silently ignored is
worse than none. Not here on purpose: tax rates and statutory charges (law: ``config/tax_regimes.py``), the pass
rules of the studies, and the caps on what Dynora may do with a signal.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

FILE = Path(__file__).resolve().parents[2] / "config" / "sleeve.yaml"

DEFAULTS = {
    "portfolio": {"names": 30, "keep_rank": 60, "capital": 500_000, "min_order": 1_000},
    "universe": {"floor_all": 5_000_000, "floor_liq": 50_000_000, "min_price": 5.0, "min_days_traded": 0.8},
    "signals": {"momentum_months": 12, "skip_months": 1, "volatility_days": 252, "combo_momvol_weight": 0.5},
    "model": {"horizon_months": 6, "smooth_months": 3, "trees": 300, "learning_rate": 0.03, "leaves": 15,
              "min_rows_per_leaf": 200, "row_sample": 0.7, "feature_sample": 0.5},
    "costs": {"brokerage_cap": 20.0, "brokerage_rate": 0.001, "dp_charge": 20.0, "gst": 0.18, "delisting_haircut": 0.5,
              "slippage": [[500_000_000, 0.001], [50_000_000, 0.0025], [10_000_000, 0.005], [0, 0.01]]},
    "assumptions": {"inflation": 0.06, "cash_tax": 0.30, "market_premium": 4.8},
    "paper": {"champion": "COMBO", "universe": "LIQ", "max_days_late": 10},
}


def _check(name: str, value, default):
    if isinstance(default, str):
        ok = isinstance(value, str)
    elif isinstance(default, list):
        ok = isinstance(value, list) and value and all(
            isinstance(x, list) and len(x) == 2 and all(isinstance(y, (int, float)) for y in x) for x in value)
    elif isinstance(default, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok:
        raise ValueError(f"setting {name}: {value!r} has the wrong type (default {default!r})")


def load(path: Path | None = None) -> dict:
    """``DEFAULTS`` overridden by the file."""
    path = Path(path or os.environ.get("INVESTBOT_SLEEVE") or FILE)
    out = copy.deepcopy(DEFAULTS)
    if not path.exists():
        raise FileNotFoundError(f"settings file not found: {path}")
    for section, values in (yaml.safe_load(path.read_text()) or {}).items():
        if section not in out:
            raise ValueError(f"{path.name}: unknown section {section!r}")
        for key, value in (values or {}).items():
            if key not in out[section]:
                raise ValueError(f"{path.name}: unknown setting {section}.{key}")
            _check(f"{section}.{key}", value, DEFAULTS[section][key])
            out[section][key] = value
    validate(out)
    return out


def validate(s: dict) -> None:
    p, sig, m = s["portfolio"], s["signals"], s["model"]
    rules = [
        (p["names"] >= 1 and p["keep_rank"] >= p["names"], "portfolio: keep_rank must be at least names, names at least 1"),
        (p["capital"] > 0, "portfolio.capital must be positive"),
        (0 <= sig["skip_months"] < sig["momentum_months"] <= 36, "signals: need 0 <= skip_months < momentum_months <= 36"),
        (21 <= sig["volatility_days"] <= 756, "signals.volatility_days must be 21 to 756"),
        (0 <= sig["combo_momvol_weight"] <= 1, "signals.combo_momvol_weight must be 0 to 1"),
        (m["horizon_months"] >= 1 and m["smooth_months"] >= 1, "model: horizon_months and smooth_months must be at least 1"),
        (s["paper"]["champion"] in ("COMBO", "MOMVOL", "MODEL"), "paper.champion must be COMBO, MOMVOL or MODEL"),
        (s["paper"]["universe"] in ("ALL", "LIQ"), "paper.universe must be ALL or LIQ"),
        (1 <= s["paper"]["max_days_late"] <= 10, "paper.max_days_late must be 1 to 10: later is hindsight"),
    ]
    for ok, message in rules:
        if not ok:
            raise ValueError(message)


def differences(s: dict) -> dict[str, object]:
    """``section.key`` -> value, for every setting that is not the registered one."""
    return {f"{a}.{k}": v for a, values in s.items() for k, v in values.items() if v != DEFAULTS[a][k]}


def fingerprint(s: dict, sections: tuple[str, ...] = ("portfolio", "universe", "signals", "model", "costs", "paper")) -> str:
    """Short hash of the settings that change what is decided or how it is scored."""
    return hashlib.sha256(json.dumps({k: s[k] for k in sections}, sort_keys=True).encode()).hexdigest()[:10]


S = load()
