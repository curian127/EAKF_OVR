"""Run every stage of the paper's experiments, in the order of the original script.

Each stage runs in its own process, so the caches of one figure do not have to
stay in memory while the next one runs:

    python scripts/run_all.py                 # every stage
    python scripts/run_all.py 1 2             # only figures 1 and 2
    python scripts/run_all.py fig4 fig7       # by name

Figures are neither shown nor saved unless ``--save`` or ``--show`` is given,
because a shown figure window keeps the process (and the whole run) waiting
until it is closed.  Settings other than ``--case-dir``/``--refresh`` are the
defaults; run an individual script when you need something else.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

#: Stages in the order of the original single-file script: the pilot experiment,
#: the targeted run and the network that follows it, then the remaining figures.
STAGES = (
    "fig1_observation_sites.py",
    "fig2_observation_order.py",
    "fig3_adaptive_diagnostics.py",
    "fig4_fixed_networks.py",
    "fig5_localization_necessity.py",
    "fig6_localization_comparison.py",
    "fig7_da_timing.py",
)


def select_stages(tokens: list[str]) -> list[str]:
    """Map the user's tokens to stage names, keeping the canonical order."""
    if not tokens:
        return list(STAGES)
    chosen = []
    for token in tokens:
        matches = [
            stage for stage in STAGES if token in stage or stage.startswith(f"fig{token}_")
        ]
        if not matches:
            raise SystemExit(
                f"no stage matches {token!r}; available: {', '.join(STAGES)}"
            )
        chosen.extend(matches)
    return [stage for stage in STAGES if stage in chosen]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", help="stage names or figure numbers")
    parser.add_argument("--case-dir", type=Path, default=None)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--show", action="store_true", help="show each figure")
    args = parser.parse_args(argv)

    forwarded = []
    if args.case_dir is not None:
        forwarded += ["--case-dir", str(args.case_dir)]
    if args.refresh:
        forwarded.append("--refresh")
    if args.save:
        forwarded.append("--save")
    if not args.show:
        forwarded.append("--no-show")

    for stage in select_stages(args.stages):
        print(f"=== {stage} ===", flush=True)
        subprocess.run(
            [sys.executable, str(SCRIPT_DIR / stage), *forwarded], check=True
        )


if __name__ == "__main__":
    main()
