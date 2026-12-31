"""American football analysis from player positions alone.

The thresholds are football rules of thumb in yards. They have been checked on
simulated plays only, so tune them against charted plays before relying on them.
"""
import numpy as np
from scipy.signal import savgol_filter

MPH = 3600 / 1760            # yards/second to miles/hour
ON_LINE = 2.0                # offense within this depth is on the line
TE_GAP = 3.0                 # attached this close outside the tackle = tight end
UNDER_CENTER = 2.5           # QB depth
DL_DEPTH, DB_DEPTH = 2.2, 7.5
BOX_MARGIN = 3.0             # box = tackles plus this on each side
DEEP_SAFETY = 9.5
PRESSURE_RADIUS = 2.0
CLEAR_MARGIN = 2.5           # lineman choices scoring closer than this are ambiguous
DROPBACK_HOLD = 2.5          # seconds; a QB with the ball this long is not handing off
LINEMEN = ('C', 'G', 'T', 'OG', 'OT', 'OL', 'LS')
THROW_SPEED = 14.0           # yd/s, faster than anyone runs


def velocity(track, hz):
    """Smoothed velocity. Runs of valid samples are handled separately."""
    out = np.full_like(track, np.nan)
    good = np.isfinite(track).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
    window = max(5, int(round(0.7 * hz)) | 1)
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= window:
            out[a:b] = savgol_filter(track[a:b], window, 2, deriv=1, delta=1 / hz, axis=0)
    return out


def detect_snap(speed, hz):
    """First frame where many players move together; one man in motion is ignored."""
    moving = np.nansum(speed > 1.2, axis=1)
    need = max(5, 0.35 * speed.shape[1])
    hold = max(2, int(0.3 * hz))
    for i in range(len(moving) - hold + 1):
        if (moving[i:i + hold] >= need).all():
            return max(0, i - int(round(0.2 * hz)))
    raise ValueError('could not find the snap; add an event column with ball_snap')


def _line_of_scrimmage(pos, teams, offense, ball):
    """Line of scrimmage x and the offense's direction (+1 or -1).

    The snap is often tagged after the ball has started back to the QB, so the ball
    only counts within the gap between the two fronts.
    """
    off, dfn = pos[teams == offense, 0], pos[teams != offense, 0]
    direction = 1 if off.mean() < dfn.mean() else -1
    fronts = sorted(((off * direction).max(), (dfn * direction).min()))
    los = sum(fronts) / 2 if ball is None else np.clip(ball[0] * direction, *fronts)
    return float(los * direction), direction


def _find_offense(play, snap, pos, teams):
    names = np.unique(teams)
    linemen = [sum(play.positions.get(i) in LINEMEN for i, team in zip(play.ids, play.teams) if team == t)
               for t in names]
    if max(linemen) >= 4 and min(linemen) <= 1:
        return str(names[int(np.argmax(linemen))])
    if play.ball is not None:      # whoever has the ball just after the snap
        frames = slice(snap + int(0.4 * play.hz), snap + int(play.hz) + 1)
        gaps = np.linalg.norm(play.xy[frames] - play.ball[frames, None], axis=2)
        gaps = gaps[np.isfinite(gaps).any(axis=1)]
        if len(gaps):
            holders = np.array(play.teams)[np.nanargmin(gaps, axis=1)]
            votes = [int((holders == t).sum()) for t in names]
            if votes[0] != votes[1]:
                return str(names[int(np.argmax(votes))])
    a, b = (pos[teams == t, 0] for t in names)
    low, high = (a, b) if a.mean() < b.mean() else (b, a)
    los = (low.max() + high.min()) / 2
    on_line = [int((np.abs(x - los) <= ON_LINE).sum()) for x in (a, b)]
    if on_line[0] == on_line[1]:
        raise ValueError(f'cannot tell which team is on offense ({names[0]} or {names[1]}); specify it')
    return str(names[int(np.argmax(on_line))])


def _offensive_line(idx, depth, y, ball_y):
    """Five linemen, left-to-right by y, centered on the ball or on the QB."""
    line = []
    for i in sorted((i for i in idx if depth[i] > -ON_LINE), key=lambda i: -depth[i]):
        if all(abs(y[i] - y[j]) > 0.6 for j in line):   # drops a QB under center
            line.append(i)
    line.sort(key=lambda i: y[i])
    if len(line) < 5:
        raise ValueError('fewer than five offensive players on the line at the snap')

    def score(five):
        center = five[2]
        if ball_y is not None:
            align = abs(y[center] - ball_y)
        else:
            align = min((abs(y[i] - y[center]) for i in idx
                         if i not in five and depth[i] < depth[center] - 0.6), default=5)
        bow = 0
        if ball_y is None:   # linemen bow back from the center, who is nearest the ball
            bow = sum(abs(depth[five[2 - k]] - depth[five[2 + k]]) for k in (1, 2))
            bow += max(depth[i] for i in five) - depth[center]
        return y[five[-1]] - y[five[0]] + 2 * align + 4 * bow
    options = sorted((line[k:k + 5] for k in range(len(line) - 4)), key=score)
    unclear = ball_y is None and len(options) > 1 and score(options[1]) - score(options[0]) < CLEAR_MARGIN
    return options[0], unclear


def _offense(idx, depth, y, direction, ball_y):
    line, unclear = _offensive_line(idx, depth, y, ball_y)
    center = line[2]
    rest = [i for i in idx if i not in line]
    behind = [i for i in rest if depth[i] < depth[center] - 0.6 and abs(y[i] - y[center]) < 1.5]
    if not behind:
        raise ValueError('no quarterback found behind the center')
    qb = max(behind, key=lambda i: depth[i])
    roles = {i: 'OL' for i in line}
    roles[qb] = 'QB'
    lo, hi = y[line[0]], y[line[-1]]
    for i in rest:
        if i == qb:
            continue
        outside = max(lo - y[i], y[i] - hi)
        if depth[i] < -ON_LINE and outside < 1.5:
            roles[i] = 'RB'
        elif depth[i] > -ON_LINE - 0.5 and outside < TE_GAP:
            roles[i] = 'TE'
        else:
            roles[i] = 'WR'

    backs = [i for i in idx if roles[i] == 'RB']
    # +y is the offense's left when it is driving toward +x
    side = {i: 'left' if (y[i] - y[center]) * direction > 0 else 'right'
            for i in idx if roles[i] in ('WR', 'TE')}
    left = sum(s == 'left' for s in side.values())
    right = len(side) - left
    qb_depth = -depth[qb]
    stacked = [i for i in backs if abs(y[i] - y[qb]) < 0.8 and depth[i] < depth[qb]]
    if qb_depth < UNDER_CENTER:
        alignment = 'Under center'
    elif stacked and qb_depth < 5:
        alignment = 'Pistol'
    else:
        alignment = 'Shotgun'
    if not backs:
        name = 'Empty'
    elif len(backs) == 2 and len(stacked) == 2 and alignment == 'Under center':
        name = 'I-formation'
    elif len(backs) == 1:
        name = 'Singleback' if alignment == 'Under center' else 'One back'
    else:
        name = f'{len(backs)} backs'
    tight_ends = sum(r == 'TE' for r in roles.values())
    return roles, (lo, hi), {
        'formation': name,
        'qb_alignment': alignment,
        'qb_depth_yd': round(float(qb_depth), 1),
        'personnel': f'{len(backs)}{tight_ends}',
        'receivers': f'{max(left, right)}x{min(left, right)}',
        'ball_position': 'estimated' if ball_y is None else 'tracked',
        'warning': ('No ball position, and the five linemen are ambiguous: tight end, '
                    'receiver counts and box may be wrong') if unclear else None,
        'strong_side': 'balanced' if left == right else ('left' if left > right else 'right'),
    }


def _defense(idx, depth, y, box):
    lo, hi = box[0] - BOX_MARGIN, box[1] + BOX_MARGIN
    roles = {}
    for i in idx:
        in_box = lo <= y[i] <= hi
        roles[i] = 'DB' if not in_box or depth[i] > DB_DEPTH else ('DL' if depth[i] <= DL_DEPTH else 'LB')
    n = {r: sum(v == r for v in roles.values()) for r in ('DL', 'LB', 'DB')}
    high = sum(depth[i] >= DEEP_SAFETY and lo - 5 <= y[i] <= hi + 5 for i in idx)
    return roles, {
        'front': f"{n['DL']}-{n['LB']}-{n['DB']}",
        'box_count': n['DL'] + n['LB'],
        'safeties_high': int(high),
    }


def _listed_personnel(positions):
    """Personnel such as '11' from listed positions; None if any position is unknown."""
    groups = {'RB': 'RB', 'HB': 'RB', 'FB': 'RB', 'TE': 'TE', 'WR': 'WR', 'QB': 'QB',
              **dict.fromkeys(LINEMEN, 'OL')}
    if not all(positions):
        return None
    found = [groups.get(p, 'other') for p in positions]
    code = f"{found.count('RB')}{found.count('TE')}"
    return code + (f" ({found.count('OL')} OL)" if found.count('OL') > 5 else '')


def _qb_hold(play, snap, los, direction, qb, offense):
    """Frames after the snap until the QB gives up the ball or crosses the line."""
    after, ball = play.xy[snap:], play.ball[snap:]
    others = [i for i in offense if i != qb]
    own = np.linalg.norm(after[:, qb] - ball, axis=1)
    gaps = np.linalg.norm(after[:, others] - ball[:, None], axis=2)
    nearest = np.where(np.isfinite(gaps), gaps, np.inf).min(axis=1)
    lost = (own > nearest) | ((after[:, qb, 0] - los) * direction > 0)
    lost[:int(0.6 * play.hz)] = False          # the ball is still on its way back
    return int(np.argmax(lost)) if lost.any() else len(after) - 1


def _after_snap(play, vel, snap, los, direction, roles, offense, defense):
    hz, xy = play.hz, play.xy
    qb = next(i for i, r in roles.items() if r == 'QB')
    after = xy[snap:]

    kind, throw, source = 'unknown', None, None
    if play.throw is not None and play.throw > snap:
        kind, throw, source = 'pass', play.throw - snap, 'event tag'
    elif play.ball is not None:
        ball_speed = np.linalg.norm(velocity(play.ball, hz), axis=1)[snap:]
        start = int(0.8 * hz)                      # skip the snap itself
        fast = np.flatnonzero(ball_speed[start:] > THROW_SPEED)
        if len(fast):
            kind, throw, source = 'pass', start + int(fast[0]), 'ball speed'
        elif np.isfinite(ball_speed).any():
            kind = 'run or no throw'

    ended = throw
    if throw is None and play.sack is not None and play.sack > snap:
        kind, ended = 'sack', play.sack - snap
    elif kind == 'run or no throw':
        hold = _qb_hold(play, snap, los, direction, qb, offense)
        if hold >= DROPBACK_HOLD * hz:
            kind, ended = 'sack or scramble', hold
    until = ended if ended is not None else min(len(after) - 1, int(2.5 * hz))
    result = {'type': kind, 'throw_time_s': None if throw is None else round(throw / hz, 1),
              'throw_source': source}

    if kind != 'run or no throw':
        gaps = np.linalg.norm(after[:until + 1, defense] - after[:until + 1, [qb]], axis=2)
        close = np.flatnonzero((gaps < PRESSURE_RADIUS).any(axis=1))
        early = after[:min(until, int(2.5 * hz)) + 1, defense, 0]
        rushers = int((((early - los) * direction) < -0.5).any(axis=0).sum())
        result.update(rushers=rushers, blitz=rushers >= 5,
                      time_to_pressure_s=round(float(close[0] / hz), 1) if len(close) else None)

    separation = {}
    for i in offense:
        if roles[i] in ('WR', 'TE', 'RB'):
            gaps = np.linalg.norm(after[until, defense] - after[until, i], axis=1)
            if np.isfinite(gaps).any():
                separation[play.ids[i]] = round(float(np.nanmin(gaps)), 1)
    result['separation_yd'] = separation
    result['separation_measured_at_s'] = round(until / hz, 1)
    return result


def analyze_play(play, offense=None):
    teams = np.array(play.teams)
    names = sorted(set(play.teams))
    if len(names) != 2:
        raise ValueError(f'expected two teams, found {len(names)}: {names}')
    if offense is not None and offense not in names:
        raise ValueError(f'offense {offense!r} is not one of {names}')
    vel = np.stack([velocity(play.xy[:, i], play.hz) for i in range(len(play.ids))], axis=1)
    speed = np.linalg.norm(vel, axis=2)
    snap = play.snap if play.snap is not None else detect_snap(speed, play.hz)

    # Average the last half second for players who are set, to suppress tag noise
    start = max(0, snap - int(0.5 * play.hz))
    pos = play.xy[snap].copy()
    for i in range(len(pos)):
        recent = play.xy[start:snap + 1, i]
        if np.isfinite(recent).all() and np.nanmax(speed[start:snap + 1, i], initial=0) < 1.0:
            pos[i] = recent.mean(axis=0)
    at_snap = pos
    present = np.isfinite(pos).all(axis=1)
    counts = [int((present & (teams == t)).sum()) for t in names]
    if counts != [11, 11]:
        raise ValueError(f'need 11 players per team at the snap, found '
                         f'{names[0]}: {counts[0]}, {names[1]}: {counts[1]}')
    pos, tm = pos[present], teams[present]
    ball = play.ball[snap] if play.ball is not None else None
    if ball is not None and not np.isfinite(ball).all():
        ball = None
    offense = offense or _find_offense(play, snap, pos, tm)
    los, direction = _line_of_scrimmage(pos, tm, offense, ball)

    depth = {i: (at_snap[i, 0] - los) * direction for i in np.flatnonzero(present)}
    y = {i: at_snap[i, 1] for i in depth}
    off = [i for i in depth if teams[i] == offense]
    dfn = [i for i in depth if teams[i] != offense]
    roles, box, off_info = _offense(off, depth, y, direction, None if ball is None else ball[1])
    listed = _listed_personnel([play.positions.get(play.ids[i]) for i in off])
    off_info['personnel'] = listed or off_info['personnel']
    off_info['personnel_source'] = 'listed positions' if listed else 'alignment'
    def_roles, def_info = _defense(dfn, depth, y, box)
    roles.update(def_roles)

    players = []
    for i in sorted(roles, key=lambda i: (teams[i] != offense, play.ids[i])):
        s = speed[:, i]
        players.append({
            'player_id': play.ids[i], 'name': play.names.get(play.ids[i]),
            'listed_position': play.positions.get(play.ids[i]), 'team': play.teams[i], 'role': roles[i],
            'top_speed_mph': round(float(np.nanmax(s) * MPH), 1) if np.isfinite(s).any() else None,
            'distance_yd': round(float(np.nansum(s) / play.hz), 1),
        })
    return {
        'play_id': play.play_id,
        'offense': offense,
        'snap_time_s': round(snap / play.hz, 1),
        'line_of_scrimmage_x': round(los, 1),
        'offense_look': off_info,
        'defense_look': def_info,
        'after_snap': _after_snap(play, vel, snap, los, direction, roles, off, dfn),
        'players': players,
    }


def summarize(r):
    if 'error' in r:
        return f"Play {r['play_id']}: could not analyze - {r['error']}"
    o, d, a = r['offense_look'], r['defense_look'], r['after_snap']
    names = {p['player_id']: p['name'] or p['player_id'] for p in r['players']}
    lines = [
        f"Play {r['play_id']}: {r['offense']} on offense, snap at {r['snap_time_s']}s",
        f"  Offense: {o['qb_alignment']}, {o['formation']}, {o['personnel']} personnel, "
        f"receivers {o['receivers']} ({o['strong_side']})",
        f"  Defense: {d['front']}, {d['box_count']} in the box, {d['safeties_high']} high safeties",
    ]
    if o['warning']:
        lines.append(f"  Warning: {o['warning']}")
    text = f"  Play: {a['type']}"
    if a['throw_time_s'] is not None:
        text += f", thrown at {a['throw_time_s']}s"
    if 'rushers' in a:
        text += f", {a['rushers']} rushers{' (blitz)' if a['blitz'] else ''}"
        text += f", pressure at {a['time_to_pressure_s']}s" if a['time_to_pressure_s'] is not None else ', no pressure'
    lines.append(text)
    lines.append(f"  Separation at {a['separation_measured_at_s']}s: "
                 + ', '.join(f'{names[k]} {v}yd' for k, v in a['separation_yd'].items()))
    top = max((p for p in r['players'] if p['top_speed_mph'] is not None), key=lambda p: p['top_speed_mph'])
    lines.append(f"  Fastest: {names[top['player_id']]} ({top['role']}) {top['top_speed_mph']} mph")
    return '\n'.join(lines)


def analyze_plays(plays, offense=None):
    results = []
    for p in plays:
        try:
            results.append(analyze_play(p, offense))
        except ValueError as e:
            results.append({'play_id': p.play_id, 'error': str(e)})
    return results
