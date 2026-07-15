from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_simulation import main as run_main


DEFAULT_ARGS = [
    "--net",
    str(ROOT / "morning" / "map_morning.net.xml"),
    "--sumocfg",
    str(ROOT / "morning" / "map_morning.sumocfg"),
    "--skip-generate",
]


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *DEFAULT_ARGS, *sys.argv[1:]]
    raise SystemExit(run_main())
