"""Keep a copy of the projections as they stood just before each gameweek deadline.

The dated data/history snapshots are written by the weekly refresh (Tuesday), so for a Saturday deadline they
are four days old and miss the Thursday/Friday team news that refresh_flags.py and the news scan add to
data/current. The track record (fplvalue/accuracy.py) and outside benchmarks such as fplbench.com, which
collect projections within 24 hours of the deadline, should score what the site actually showed at the deadline.

    python scripts/deadline_snapshot.py --check   # prints due=true|false (also to $GITHUB_OUTPUT); stdlib only
    python scripts/deadline_snapshot.py           # refresh flags, then copy data/current to data/deadline/gw<N>/

Run hourly: inside the window before a deadline each run refreshes and overwrites gw<N>/, so the last run
before the deadline wins. Once the deadline has passed nothing is written.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
CURRENT_DIR = BASE_DIR / 'data' / 'current'
DEADLINE_DIR = BASE_DIR / 'data' / 'deadline'
WINDOW = timedelta(hours=3)        # start snapshotting this long before the deadline
MARGIN = timedelta(minutes=5)      # a run that finishes after the deadline would be useless
FILES = ['projections.csv', 'players.csv', 'meta.json', 'projection_meta.json', 'captains.csv']


def next_deadline() -> tuple[int, datetime] | None:
    with open(CURRENT_DIR / 'events.csv', newline='') as f:
        for row in csv.DictReader(f):
            if row.get('is_next', '').lower() == 'true':
                return int(row['id']), datetime.fromisoformat(row['deadline_time'].replace('Z', '+00:00'))
    return None


def due(now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    nxt = next_deadline()
    return nxt is not None and MARGIN < nxt[1] - now <= WINDOW


def snapshot() -> None:
    sys.path.insert(0, str(BASE_DIR / 'scripts'))
    from refresh_flags import main as refresh_flags
    refresh_flags()     # latest flags / news / prices, or a full refresh if FPL has results we lack
    nxt = next_deadline()
    now = datetime.now(timezone.utc)
    if nxt is None or nxt[1] <= now:
        print('no upcoming deadline, nothing saved')
        return
    gw, deadline = nxt
    out = DEADLINE_DIR / f'gw{gw}'
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (CURRENT_DIR / name).exists():
            shutil.copy2(CURRENT_DIR / name, out / name)
    (out / 'snapshot.json').write_text(json.dumps({
        'gameweek': gw, 'deadline': deadline.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'taken_at': now.strftime('%Y-%m-%dT%H:%M:%SZ')}, indent=2) + '\n')
    print(f'GW{gw} deadline snapshot saved to {out.relative_to(BASE_DIR)} ({(deadline - now)} before the deadline)')


if __name__ == '__main__':
    if '--check' in sys.argv:
        flag = 'true' if due() else 'false'
        print(f'due={flag}')
        if os.environ.get('GITHUB_OUTPUT'):
            with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
                f.write(f'due={flag}\n')
    else:
        snapshot()
