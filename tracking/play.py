"""Player positions for one play, plus the CSV reader for tag data (RFID/UWB/GPS).

Field coordinates are yards: x runs 0-120 including both end zones, y runs 0-53.3.
"""
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

FIELD_LENGTH = 120.0
FIELD_WIDTH = 160 / 3
YARDS_PER_METRE = 1.0936133

ALIASES = {
    'player': ('player_id', 'nflId', 'nfl_id'),
    'team': ('team', 'club'),
    'frame': ('frame', 'frameId', 'frame_id', 'frame.id'),
    'time': ('time_s',),
    'play': ('playId', 'play_id'),
    'game': ('gameId', 'game_id'),
    'event': ('event',),
}
THROW_EVENTS = {'pass_forward', 'pass_shovel'}
SACK_EVENTS = {'qb_sack', 'qb_strip_sack'}
BALL_NAMES = {'ball', 'football'}


@dataclass
class Play:
    play_id: str
    hz: float
    ids: List[str]
    teams: List[str]
    xy: np.ndarray                       # (frames, players, 2)
    ball: Optional[np.ndarray] = None    # (frames, 2)
    snap: Optional[int] = None           # frame index, detected when missing
    throw: Optional[int] = None          # frame index, when the data tags it
    sack: Optional[int] = None           # frame index, when the data tags it
    names: Dict[str, str] = field(default_factory=dict)      # player id -> name
    positions: Dict[str, str] = field(default_factory=dict)  # player id -> listed position
    truth: Dict = field(default_factory=dict)  # simulator only


def fill_gaps(track, max_gap):
    """Interpolate short dropouts in an (frames, 2) track; longer gaps stay NaN."""
    track = track.copy()
    good = np.flatnonzero(np.isfinite(track).all(axis=1))
    for a, b in zip(good[:-1], good[1:]):
        if 1 < b - a <= max_gap + 1:
            w = (np.arange(a + 1, b) - a)[:, None] / (b - a)
            track[a + 1:b] = track[a] * (1 - w) + track[b] * w
    return track


def _number(row, column, line):
    if row[column] in ('', 'NA', None):     # sensor dropout
        return np.nan
    try:
        value = float(row[column])
    except (TypeError, ValueError):
        raise ValueError(f"line {line}: '{column}' is not a number: {row[column]!r}")
    return value if np.isfinite(value) else np.nan


def read_roster(stream):
    """Read a player list: id plus listed position and/or name. Returns (names, positions)."""
    reader = csv.DictReader(stream)
    header = reader.fieldnames or []
    pid = next((c for c in ALIASES['player'] if c in header), None)
    position = next((c for c in ('position', 'PositionAbbr', 'officialPosition') if c in header), None)
    name = next((c for c in ('name', 'displayName') if c in header), None)
    split_name = 'FirstName' in header and 'LastName' in header
    if not pid or not (position or name or split_name):
        raise ValueError('player list needs a player_id column plus position and/or name. '
                         f"Found: {', '.join(header)}")
    names, positions = {}, {}
    for row in reader:
        full = row[name] if name else f"{row['FirstName']} {row['LastName']}" if split_name else ''
        if full and full.strip():
            names[row[pid]] = full.strip()
        if position and row[position] not in ('', 'NA', None):
            positions[row[pid]] = row[position].strip().upper()
    return names, positions


def add_roster(plays, roster):
    names, positions = roster
    for p in plays:
        p.names.update({i: names[i] for i in p.ids if i in names})
        p.positions.update({i: positions[i] for i in p.ids if i in positions})
    return plays


def read_csv(stream, hz=10.0, units='yards') -> List[Play]:
    """Read tag tracking. Needs player, team, x, y and either frame or time_s."""
    reader = csv.DictReader(stream)
    header = reader.fieldnames or []
    col = {k: next((n for n in names if n in header), None) for k, names in ALIASES.items()}
    missing = [k for k in ('player', 'team') if not col[k]]
    missing += [k for k in ('x', 'y') if k not in header]
    if not (col['frame'] or col['time']):
        missing.append('frame or time_s')
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(missing)}. Found: {', '.join(header)}")

    scale = {'yards': 1.0, 'metres': YARDS_PER_METRE}[units]
    grouped, names = defaultdict(list), {}
    for line, row in enumerate(reader, start=2):
        key = '/'.join(row[col[k]] for k in ('game', 'play') if col[k]) or 'play'
        if col['frame']:
            frame = _number(row, col['frame'], line)
        else:
            frame = _number(row, col['time'], line) * hz
        if not np.isfinite(frame):
            raise ValueError(f"line {line}: missing frame/time")
        if row.get('displayName') not in ('', 'NA', None):
            names[row[col['player']]] = row['displayName']
        grouped[key].append((int(round(frame)), row[col['player']], row[col['team']],
                             _number(row, 'x', line) * scale, _number(row, 'y', line) * scale,
                             row[col['event']] if col['event'] else ''))
    if not grouped:
        raise ValueError('CSV has no data rows')
    return add_roster([_build(key, rows, hz) for key, rows in grouped.items()], (names, {}))


def _build(key, rows, hz):
    first = min(r[0] for r in rows)
    count = max(r[0] for r in rows) - first + 1
    if count > 60 * 60 * hz:
        raise ValueError(f'play {key} spans over an hour; split the recording into plays')
    tracks, teams, snap, throw, sack = {}, {}, None, None, None
    ball = np.full((count, 2), np.nan)
    has_ball = False
    for frame, player, team, x, y, event in rows:
        i = frame - first
        if event == 'ball_snap':
            snap = i
        elif event in THROW_EVENTS:
            throw = i if throw is None else min(throw, i)
        elif event in SACK_EVENTS:
            sack = i if sack is None else min(sack, i)
        if team.lower() in BALL_NAMES or player.lower() in BALL_NAMES:
            ball[i], has_ball = (x, y), True
            continue
        if player not in tracks:
            tracks[player] = np.full((count, 2), np.nan)
            teams[player] = team
        tracks[player][i] = (x, y)
    if not tracks:
        raise ValueError(f'play {key} has no players')
    gap = int(hz / 2)
    ids = list(tracks)
    return Play(key, hz, ids, [teams[i] for i in ids],
                np.stack([fill_gaps(tracks[i], gap) for i in ids], axis=1),
                fill_gaps(ball, gap) if has_ball else None, snap, throw, sack)


def write_csv(plays, stream):
    out = csv.writer(stream)
    out.writerow(['play_id', 'frame', 'player_id', 'team', 'x', 'y'])
    for p in plays:
        for f in range(len(p.xy)):
            for j, player in enumerate(p.ids):
                out.writerow([p.play_id, f, player, p.teams[j], *np.round(p.xy[f, j], 3)])
            if p.ball is not None:
                out.writerow([p.play_id, f, 'ball', 'football', *np.round(p.ball[f], 3)])
