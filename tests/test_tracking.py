import io
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking import lidar
from tracking.football import analyze_play, summarize
from tracking.play import add_roster, read_csv, read_roster, write_csv
from tracking.simulate import DEFENSES, EXPECTED, OFFENSES, save_scan, scan, simulate_play

CASES = list(itertools.product(OFFENSES, DEFENSES, (False, True), (1, -1)))


@pytest.mark.parametrize('off,dfn,blitz,direction', CASES)
@pytest.mark.parametrize('with_ball', [True, False])
def test_reads_the_play(off, dfn, blitz, direction, with_ball):
    p = simulate_play(off, dfn, blitz, seed=3, direction=direction)
    if not with_ball:
        p.ball = None
    r = analyze_play(p)
    o = r['offense_look']
    assert r['offense'] == 'OFF'
    if with_ball:
        assert o['warning'] is None
    look = (o['qb_alignment'], o['formation'], o['personnel'], o['receivers'])
    if look != EXPECTED[off]:
        assert o['warning']      # only acceptable when flagged, which needs a missing ball
    if not o['warning']:
        assert r['defense_look']['front'] == dfn
    assert abs(r['snap_time_s'] - p.truth['snap'] / p.hz) <= 0.3
    assert r['after_snap']['rushers'] == p.truth['rushers']
    if with_ball:
        assert r['after_snap']['type'] == 'pass'
        assert abs(r['after_snap']['throw_time_s'] - p.truth['throw_s']) <= 0.4


def test_strong_side_does_not_depend_on_direction():
    for direction in (1, -1):
        r = analyze_play(simulate_play('shotgun_trips', direction=direction))
        assert r['offense_look']['strong_side'] == 'left'


def test_csv_round_trip_and_metres():
    p = simulate_play()
    f = io.StringIO()
    write_csv([p], f)
    back = read_csv(io.StringIO(f.getvalue()))[0]
    np.testing.assert_allclose(back.xy, p.xy, atol=0.001)
    metric = read_csv(io.StringIO('player_id,team,frame,x,y\na,T,0,10,0\n'), units='metres')[0]
    assert metric.xy[0, 0, 0] == pytest.approx(10.936, abs=0.001)


def test_nfl_style_columns_and_snap_event():
    text = ('gameId,playId,nflId,frameId,club,x,y,event\n'
            '1,7,42,1,KC,30,20,NA\n1,7,42,2,KC,31,20,ball_snap\n1,7,NA,1,football,32,20,NA\n')
    p = read_csv(io.StringIO(text))[0]
    assert (p.play_id, p.snap, p.ids) == ('1/7', 1, ['42'])
    assert p.ball is not None


def test_bad_input_is_explained():
    with pytest.raises(ValueError, match='missing column'):
        read_csv(io.StringIO('a,b\n1,2\n'))
    p = simulate_play()
    p.xy[:, 0] = np.nan
    with pytest.raises(ValueError, match='need 11 players'):
        analyze_play(p)


@pytest.mark.parametrize('off', list(OFFENSES))
def test_lidar_formation(off, tmp_path):
    p = simulate_play(off, '4-3-4', seed=1)
    save_scan(tmp_path / 'scan.npz', scan(p), p.hz)
    r = analyze_play(lidar.track(*lidar.load_npz(tmp_path / 'scan.npz')))
    o = r['offense_look']
    assert (o['qb_alignment'], o['formation'], o['personnel'], o['receivers']) == EXPECTED[off]
    assert r['defense_look']['front'] == '4-3-4'


def test_api():
    from api.server import app
    f = io.StringIO()
    write_csv([simulate_play()], f)
    client = app.test_client()
    ok = client.post('/analyze/football', data={'tracking': (io.BytesIO(f.getvalue().encode()), 'p.csv')})
    assert ok.status_code == 200
    assert ok.get_json()['plays'][0]['defense_look']['front'] == '4-2-5'
    assert client.post('/analyze/football').status_code == 400


def test_missing_positions_and_dotted_frame_column():
    text = ('gameId,playId,nflId,frame.id,team,x,y\n'
            '1,7,42,1,home,30,20\n1,7,42,2,home,NA,NA\n1,7,42,3,home,32,20\n')
    p = read_csv(io.StringIO(text))[0]
    np.testing.assert_allclose(p.xy[:, 0, 0], [30, 31, 32])


@pytest.mark.parametrize('direction', [1, -1])
def test_snap_tagged_after_ball_has_left(direction):
    p = simulate_play('shotgun_2x2', '4-2-5', direction=direction)
    p.snap = p.truth['snap'] + 2
    r = analyze_play(p)
    assert r['offense'] == 'OFF'
    assert r['offense_look']['qb_alignment'] == 'Shotgun'
    assert abs(r['line_of_scrimmage_x'] - 50) < 1


def test_roster_sets_personnel_and_names():
    p = simulate_play('shotgun_2x2')     # one tight end by alignment
    listed = {i: ('G' if i.startswith('OL') else i.rstrip('0123456789')) for i in p.ids}
    listed['WR2'] = 'TE'                 # a tight end split out wide
    rows = ''.join(f'{i},{pos},Name {i}\n' for i, pos in listed.items())
    add_roster([p], read_roster(io.StringIO('player_id,position,name\n' + rows)))
    r = analyze_play(p)
    assert (r['offense_look']['personnel'], r['offense_look']['personnel_source']) == ('12', 'listed positions')
    assert 'Name WR2' in summarize(r)

    del p.positions['WR3']               # incomplete list falls back to alignment
    look = analyze_play(p)['offense_look']
    assert (look['personnel'], look['personnel_source']) == ('11', 'alignment')


def test_nfl_roster_columns():
    names, positions = read_roster(io.StringIO('nflId,FirstName,LastName,PositionAbbr\n7,Al,Bo,FB\n'))
    assert (names, positions) == ({'7': 'Al Bo'}, {'7': 'FB'})
    with pytest.raises(ValueError, match='player list needs'):
        read_roster(io.StringIO('a,b\n1,2\n'))


def test_api_accepts_player_list():
    from api.server import app
    f = io.StringIO()
    write_csv([simulate_play()], f)
    r = app.test_client().post('/analyze/football', data={
        'tracking': (io.BytesIO(f.getvalue().encode()), 'p.csv'),
        'players': (io.BytesIO(b'player_id,name\nQB,Pat Smith\n'), 'r.csv')})
    assert r.status_code == 200
    assert any(q['name'] == 'Pat Smith' for q in r.get_json()['plays'][0]['players'])


def test_listed_linemen_decide_the_offense():
    p = simulate_play()
    p.ball = p.ball * 0 + p.xy[:, [p.ids.index('DL1')]][:, 0]    # misleading ball track
    p.positions = {i: 'G' for i in p.ids if i.startswith('OL')}
    assert analyze_play(p)['offense'] == 'OFF'


def test_tagged_shovel_pass_is_a_pass():
    head = 'playId,nflId,frameId,club,x,y,event\n'
    rows = ['7,42,%d,KC,30,20,%s\n' % (f, e) for f, e in
            [(1, 'NA'), (2, 'ball_snap'), (3, 'NA'), (4, 'pass_shovel'), (5, 'pass_arrived')]]
    assert read_csv(io.StringIO(head + ''.join(rows)))[0].throw == 3

    p = simulate_play()
    p.ball, p.snap, p.throw = None, p.truth['snap'], p.truth['snap'] + 17
    after = analyze_play(p)['after_snap']
    assert (after['type'], after['throw_time_s'], after['throw_source']) == ('pass', 1.7, 'event tag')
    assert after['rushers'] == p.truth['rushers']


def _held_ball(blitz=False):
    p = simulate_play(blitz=blitz)
    start = p.truth['snap'] + 4
    p.ball[start:] = p.xy[start:, p.ids.index('QB')]
    return p


@pytest.mark.parametrize('blitz', [True, False])
def test_untagged_dropback_reports_pressure(blitz):
    p = _held_ball(blitz)
    after = analyze_play(p)['after_snap']
    assert after['type'] == 'sack or scramble'
    assert (after['rushers'], after['blitz']) == (p.truth['rushers'], blitz)
    assert after['time_to_pressure_s'] is not None


def test_tagged_sack():
    p = _held_ball()
    p.snap, p.sack = p.truth['snap'], p.truth['snap'] + 30
    assert analyze_play(p)['after_snap']['type'] == 'sack'
    text = 'playId,nflId,frameId,club,x,y,event\n7,42,1,KC,30,20,ball_snap\n7,42,2,KC,30,20,qb_sack\n'
    assert read_csv(io.StringIO(text))[0].sack == 1


def test_handoff_is_still_a_run():
    p = simulate_play()
    start = p.truth['snap'] + 10
    seconds = np.arange(len(p.xy) - start)[:, None] / p.hz
    run = p.xy[start, p.ids.index('QB')] + seconds * [5.0, 0]     # back takes it at the QB
    p.xy[start:, p.ids.index('RB1')] = p.ball[start:] = run
    after = analyze_play(p)['after_snap']
    assert after['type'] == 'run or no throw' and 'rushers' not in after
