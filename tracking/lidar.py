"""Player tracks from LiDAR point clouds.

Input points must already be merged from all sensors and calibrated to field
coordinates in yards, z up from the turf. LiDAR cannot see jerseys, so players get
anonymous ids, and the teams are split 11/11 by side of the ball before the snap.
"""
import numpy as np
from sklearn.cluster import DBSCAN

from tracking.play import FIELD_LENGTH, FIELD_WIDTH, Play

MIN_Z, MAX_Z = 0.4, 2.5
GATE = 1.0          # a point belongs to a player predicted within this distance


def load_npz(path):
    """npz holding `points` (rows of frame, x, y, z) and `hz`."""
    with np.load(path, allow_pickle=False) as f:
        points, hz = f['points'], float(f['hz'])
    if points.ndim != 2 or points.shape[1] != 4 or not len(points):
        raise ValueError('points must have rows of frame, x, y, z')
    frames = points[:, 0].astype(int)
    return [points[frames == i, 1:] for i in range(frames.min(), frames.max() + 1)], hz


def _players_only(p):
    keep = ((p[:, 2] > MIN_Z) & (p[:, 2] < MAX_Z) & (p[:, 0] >= 0) & (p[:, 0] <= FIELD_LENGTH)
            & (p[:, 1] >= 0) & (p[:, 1] <= FIELD_WIDTH))
    return p[keep, :2]


def _middle(p):
    """Center of the visible outline; a plain mean leans toward the nearest sensor."""
    return (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0)) / 2


def track(clouds, hz, play_id='lidar'):
    clouds = [_players_only(c) for c in clouds]
    still = np.concatenate(clouds[:max(1, int(0.5 * hz))])
    if not len(still):
        raise ValueError('no player-height points on the field')
    labels = DBSCAN(eps=0.3, min_samples=8).fit_predict(still)
    pos = np.array([_middle(still[labels == k]) for k in range(labels.max() + 1)]).reshape(-1, 2)
    if len(pos) != 22:
        raise ValueError(f'found {len(pos)} people before the snap, need exactly 22 '
                         '(remove officials and start the clip with both teams set)')
    order = np.argsort(pos[:, 0])
    pos = pos[order]

    vel = np.zeros_like(pos)
    out = np.empty((len(clouds), 22, 2))
    for f, cloud in enumerate(clouds):
        guess = pos + vel / hz
        new = guess.copy()
        if len(cloud):
            d = np.linalg.norm(cloud[:, None] - guess[None], axis=2)
            owner = np.where(d.min(axis=1) < GATE, d.argmin(axis=1), -1)
            for k in range(22):
                mine = cloud[owner == k]
                if len(mine) >= 4:
                    new[k] = guess[k] + 0.7 * (_middle(mine) - guess[k])
        vel = 0.6 * vel + 0.4 * (new - pos) * hz if f else vel
        pos = new
        out[f] = pos
    return Play(play_id, hz, [f'P{i + 1}' for i in range(22)], ['A'] * 11 + ['B'] * 11, out)
