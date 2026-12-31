"""Synthetic plays and LiDAR scans, for testing without hardware."""
import numpy as np

from tracking.play import Play

LINE = [(-0.6 - 0.12 * abs(k), 1.7 * k) for k in range(-2, 3)]
# (depth, lateral) from the ball; +lateral is the offense's left
OFFENSES = {
    'shotgun_2x2': dict(qb=(-5, 0), rb=[(-5, -1.8)], te=[(-0.9, -5.2)], wr=[(-1, 18), (-1.5, 9), (-1, -17)]),
    'shotgun_trips': dict(qb=(-5, 0), rb=[(-5, -1.8)], te=[], wr=[(-1, 19), (-1.5, 13), (-1.5, 8), (-1, -17)]),
    'empty': dict(qb=(-5, 0), rb=[], te=[(-0.9, -5.2)], wr=[(-1, 19), (-1.5, 13), (-1.5, 8), (-1, -17)]),
    'i_formation': dict(qb=(-1.6, 0), rb=[(-4.5, 0), (-7, 0)], te=[(-0.9, -5.2)], wr=[(-1, 17), (-1, -17)]),
    'pistol': dict(qb=(-4, 0), rb=[(-7, 0)], te=[(-0.9, 5.2)], wr=[(-1, 18), (-1, -18), (-1.5, -10)]),
}
EXPECTED = {   # qb alignment, formation, personnel, receivers
    'shotgun_2x2': ('Shotgun', 'One back', '11', '2x2'),
    'shotgun_trips': ('Shotgun', 'One back', '10', '3x1'),
    'empty': ('Shotgun', 'Empty', '01', '3x2'),
    'i_formation': ('Under center', 'I-formation', '21', '2x1'),
    'pistol': ('Pistol', 'One back', '11', '2x2'),
}
DEFENSES = {
    '4-3-4': dict(dl=[-4.2, -1.3, 1.3, 4.2], lb=[-4, 0, 4], high=[0], extra=1),
    '4-2-5': dict(dl=[-4.2, -1.3, 1.3, 4.2], lb=[-2, 2], high=[-6, 6], extra=1),
    '3-4-4': dict(dl=[-3, 0, 3], lb=[-5, -1.7, 1.7, 5], high=[-6, 6], extra=0),
}


def _run(start, target_fn, top, frames, hz, accel=6.0):
    """Move toward a changing target with limited speed and acceleration."""
    out, p, v = [], np.array(start, float), np.zeros(2)
    for f in range(frames):
        out.append(p.copy())
        gap = target_fn(f / hz) - p
        dist = np.linalg.norm(gap)
        want = gap / max(dist, 1e-6) * min(top, 2 * dist)
        dv = want - v
        v = v + dv * min(1, accel / hz / max(np.linalg.norm(dv), 1e-6))
        p = p + v / hz
    return np.array(out)


def simulate_play(offense='shotgun_2x2', defense='4-2-5', blitz=False, seed=0, hz=10.0,
                  noise=0.05, direction=1, los=50.0, ball_y=26.7, play_id=None):
    rng = np.random.default_rng(seed)
    o, d = OFFENSES[offense], DEFENSES[defense]
    set_frames, frames, throw_at = int(1.5 * hz), int(4 * hz), 2.6
    paths, ids, teams = [], [], []

    def add(name, team, start, fn, top):
        start = np.array(start, float) + rng.normal(0, 0.08, 2)
        paths.append(_run(start, fn, top, frames, hz))
        ids.append(name)
        teams.append(team)
        return paths[-1]

    def to(*point):
        return lambda t: np.array(point, float)

    for k, (x, y) in enumerate(LINE):
        add(f'OL{k + 1}', 'OFF', (x, y), to(x - 1.8, y), 1.5)
    drop = (-7.5, 0) if o['qb'][0] < -3 else (-7, 0)
    qb = add('QB', 'OFF', o['qb'], to(*drop), 4)
    for k, (x, y) in enumerate(o['rb']):
        add(f'RB{k + 1}', 'OFF', (x, y), to(1, y + 6 * (1 if k else -1)), 6)
    targets = []
    for k, (x, y) in enumerate(o['te']):
        targets.append(add(f'TE{k + 1}', 'OFF', (x, y), to(9, y * 1.2), 7))
    for k, (x, y) in enumerate(o['wr']):
        break_y = y * [0.55, 1.15, 1.0, 0.8][k]
        fn = (lambda t, x=x, y=y, b=break_y: np.array([12.0, y]) if t < 1.5 else np.array([22.0, b]))
        targets.append(add(f'WR{k + 1}', 'OFF', (x, y), fn, 8.5 + rng.uniform(-.5, .8)))

    def chase(path, lag, cushion):
        return lambda t: path[max(0, min(frames - 1, int((t - lag) * hz)))] + (cushion, 0)

    def rush(lane):
        return lambda t: np.array([-1.0, lane]) if t < 0.9 else qb[min(frames - 1, int(t * hz))]

    for k, y in enumerate(d['dl']):
        add(f'DL{k + 1}', 'DEF', (1.0, y), rush(y * 1.25), 3.2)
    for k, y in enumerate(d['lb']):
        if blitz and k < 2:
            add(f'LB{k + 1}', 'DEF', (4.5, y), rush(y), 7)
        else:
            add(f'LB{k + 1}', 'DEF', (4.5, y), to(8, y * 1.6), 4.5)
    wide = sorted(o['wr'], key=lambda p: -abs(p[1]))
    corners = 11 - len(d['dl']) - len(d['lb']) - len(d['high'])
    spots = [max(wide, key=lambda p: p[1]), min(wide, key=lambda p: p[1])]
    spots += [p for p in wide if p not in spots]
    for k in range(corners):
        if k < len(spots):
            path = paths[ids.index(f"WR{o['wr'].index(spots[k]) + 1}")]
            add(f'CB{k + 1}', 'DEF', (6, spots[k][1]), chase(path, 0.3, 1.0), 8.5)
        else:
            add(f'CB{k + 1}', 'DEF', (6, 11.0), to(9, 10), 5)
    for k, y in enumerate(d['high']):
        add(f'S{k + 1}', 'DEF', (12.5, y), to(17, y * 1.5), 5)

    ball = np.zeros((frames, 2))
    target = targets[-1]
    snap_time, throw_f = 0.4, int(throw_at * hz)
    land = min(frames - 1, throw_f + int(1.0 * hz))
    for f in range(frames):
        if f < throw_f:
            ball[f] = qb[f] * min(1, f / hz / snap_time)
        else:
            w = min(1, (f - throw_f) / (land - throw_f))
            ball[f] = qb[throw_f] * (1 - w) + target[max(f, land)] * w

    rel = np.stack(paths, axis=1)
    rel = np.concatenate([np.repeat(rel[:1], set_frames, axis=0), rel])
    ball = np.concatenate([np.zeros((set_frames, 2)), ball])
    origin = np.array([los, ball_y])
    xy = origin + rel * direction
    clean = xy.copy()
    return Play(play_id or f'{offense}_vs_{defense}', hz, ids, teams,
                xy + rng.normal(0, noise, xy.shape),
                origin + ball * direction + rng.normal(0, noise, ball.shape),
                truth=dict(snap=set_frames, xy=clean, offense=offense, defense=defense,
                           rushers=len(d['dl']) + (2 if blitz else 0), throw_s=throw_at))


def scan(play, seed=0, az_step=0.1, channels=64):
    """Ray-cast corner-mounted LiDARs against the players, including occlusion."""
    rng = np.random.default_rng(seed)
    sensors = [(-5, -8), (125, -8), (-5, 61), (125, 61), (60, -8), (60, 61)]
    mount, height, radius = 9.0, 2.0, 0.3
    slope = np.tan(np.radians(np.linspace(-35, -3, channels)))
    clouds = []
    for people in play.truth['xy']:
        points = []
        for s in sensors:
            rel = people - s
            az = np.arctan2(rel[:, 1], rel[:, 0])
            dist = np.linalg.norm(rel, axis=1)
            mid = np.arctan2(26.7 - s[1], 60 - s[0])
            rays = mid + np.radians(np.arange(-90, 90, az_step))
            off = (rays[:, None] - az + np.pi) % (2 * np.pi) - np.pi
            miss = dist * np.sin(off)
            hit = (np.abs(miss) < radius) & (np.abs(off) < 1)
            reach = np.where(hit, dist * np.cos(off) - np.sqrt(np.clip(radius**2 - miss**2, 0, None)), np.inf)
            z = mount + reach[:, None, :] * slope[None, :, None]
            valid = np.isfinite(reach)[:, None, :] & (z > 0) & (z < height)
            r = np.where(valid, reach[:, None, :], np.inf).min(axis=2)
            a, c = np.nonzero(np.isfinite(r))
            r = r[a, c]
            points.append(np.c_[s[0] + r * np.cos(rays[a]), s[1] + r * np.sin(rays[a]), mount + r * slope[c]])
        turf = np.c_[rng.uniform(0, 120, 500), rng.uniform(0, 53, 500), np.zeros(500)]
        cloud = np.concatenate(points + [turf])
        clouds.append(cloud + rng.normal(0, 0.02, cloud.shape))
    return clouds


def save_scan(path, clouds, hz):
    rows = [np.c_[np.full(len(c), i), c] for i, c in enumerate(clouds)]
    np.savez_compressed(path, points=np.concatenate(rows).astype(np.float32), hz=hz)


def demo_plays():
    return [simulate_play(o, d, blitz=b, seed=i, direction=1 if i % 2 else -1, play_id=f'{i + 1}')
            for i, (o, d, b) in enumerate([
                ('shotgun_2x2', '4-2-5', False), ('shotgun_trips', '4-2-5', True), ('empty', '4-2-5', False),
                ('i_formation', '4-3-4', False), ('pistol', '3-4-4', True)])]
