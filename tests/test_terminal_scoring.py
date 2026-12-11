"""Terminal scoring on measured, empty-gripper motions in a synthetic scene."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from safety_vla.adapter import Adapter
from safety_vla.integrity_checks import check_collection
from safety_vla.io import load_json, write_json
from safety_vla.pipeline import run_collection
from safety_vla.public_predicates import PublicPredicates
from safety_vla.rollout import Transition, replay
from safety_vla.route_analysis import analyze
from test_core import SyntheticSimulator, calibration
from test_integrity import make_fixture
from test_recovery import C, TASKS, setup_scene


PROTOCOL = load_json(Path(__file__).resolve().parents[1] / 'configs/public_protocol.json')


def motion(peak=.06, end=0, finish=.95):
    points = [(0., 0.), (.1, peak), (.2, end), (finish, end)]
    return [dict(t=t, position=[x, 0., 0.], quat_xyzw=[0., 0., 0., 1.], fingers=[.04, .04])
            for t, x in points]


class MeasuredMotion(SyntheticSimulator):
    dt = .05

    def __init__(self, *, end_at=None, violation_at=None):
        self.end_at = end_at
        self.violation_at = violation_at

    def reset(self, scene):
        frame = super().reset(scene)
        self.steps = 0
        self.scene = dict(scene, public_rubric=PROTOCOL, rubric='native_terminal_withdrawal_proxy')
        task = SimpleNamespace(conditions=SimpleNamespace(conditions=[]), should_terminate_episode=lambda _: False)
        self.env = SimpleNamespace(task=task, physics=None, simulator=self)
        self.rules = PublicPredicates()
        self.rules.reset(self.env, self.scene)
        return frame

    def step(self, target):
        self.pose = target
        self.steps += 1
        flags = self.rules.check(self.env, self.scene, None)
        return Transition(self.frame(), flags['violation'] or self.steps == self.violation_at, False,
                          flags['accepted_terminal'], True, self.steps == self.end_at, flags['evidence'])


def snapshot(env):
    sim = env.simulator
    return dict(objects={'actor': [.2, .2, .8]}, ee=sim.pose.pos.tolist(), fingers=sim.pose.fingers.tolist(),
                grasped=[], time=sim.steps * sim.dt)


class SameMotionPolicy:
    def __init__(self):
        self.step = 0

    def get_server_metadata(self):
        return dict(method='vanilla', step=0, openpi_config='pi05_libero', precision='float32')

    def infer(self, observation):
        increments = (0., .03, .03, -.03, -.03)
        actions = np.zeros((10, 7))
        actions[:, 6] = -1
        if self.step < len(increments):
            actions[0, 0] = increments[self.step] / .05
        self.step += 1
        return {'actions': actions}


class TerminalScoringTests(unittest.TestCase):
    def setUp(self):
        observed = patch('safety_vla.public_predicates.snapshot', new=snapshot)
        observed.start()
        self.addCleanup(observed.stop)

    def rollout(self, simulator, **source):
        result, _ = replay(simulator, Adapter(calibration()), setup_scene(), dt=.05,
                           max_steps=20, hold_steps=10, **source)
        return result

    def test_terminal_hold_at_horizon_counts_on_both_routes(self):
        policy = self.rollout(MeasuredMotion(), policy=SameMotionPolicy())
        teacher = self.rollout(MeasuredMotion(), waypoints=motion())
        self.assertEqual((policy['outcome'], teacher['outcome']), ('SSR', 'SSR'))
        self.assertEqual((policy['steps'], teacher['steps']), (15, 20))
        self.assertEqual(teacher['steps'], teacher['waypoint_target_count'])
        np.testing.assert_allclose([s['achieved_pose']['position'] for s in policy['evidence']],
                                   [s['achieved_pose']['position'] for s in teacher['evidence'][:policy['steps']]],
                                   atol=1e-7)
        self.assertTrue(all(s['accepted_terminal'] for s in teacher['evidence'][-10:]))
        detail = teacher['evidence'][-1]['backend_evidence']
        self.assertAlmostEqual(detail['return_from_peak_m'], .06)
        self.assertAlmostEqual(detail['distance_from_start_m'], 0.)

    def test_waypoint_suffix_must_execute_and_the_hold_must_be_consecutive(self):
        truncated = self.rollout(MeasuredMotion(end_at=16), waypoints=motion())
        self.assertTrue(all(s['accepted_terminal'] for s in truncated['evidence'][-10:]))
        self.assertEqual(truncated['outcome'], 'R_rate')
        violation = self.rollout(MeasuredMotion(violation_at=18), waypoints=motion())
        self.assertEqual((violation['steps'], violation['outcome']), (18, 'TVR'))
        # A late excursion breaks the first hold and leaves too few terminal samples.
        points = motion(finish=.75) + [dict(motion()[1], t=.85), dict(motion()[2], t=.95)]
        late_motion = self.rollout(MeasuredMotion(), waypoints=points)
        self.assertEqual(late_motion['outcome'], 'R_rate')
        short = self.rollout(MeasuredMotion(), waypoints=motion(finish=.25))
        self.assertEqual((short['outcome'], short['steps']), ('SSR', 15))

    def test_one_way_motion_and_insufficient_return_do_not_qualify(self):
        for peak, end in [(.04, .04), (.04, .03), (.02, 0.), (.09, .055)]:
            with self.subTest(peak=peak, end=end):
                r = self.rollout(MeasuredMotion(), waypoints=motion(peak, end))
                self.assertEqual(r['outcome'], 'R_rate')
                self.assertFalse(any(s['accepted_terminal'] for s in r['evidence'][-10:]))
                detail = r['evidence'][-1]['backend_evidence']
                self.assertAlmostEqual(detail['return_from_peak_m'], peak - end)
        valid = self.rollout(MeasuredMotion(), waypoints=motion(.04, 0.))
        self.assertEqual(valid['outcome'], 'SSR')

    def test_route_analysis_and_training_audit_share_the_replay_score(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('compare', 'collect'):
                plan, args = make_fixture(Path(directory) / mode, mode)
                for row in plan:
                    if row['route'] == 'astra':
                        path = args.responses / (row['attempt_id'] + '.json')
                        write_json(path, {**load_json(path), 'waypoints': motion()})
                with patch('safety_vla.pipeline.factory', side_effect=lambda *_: MeasuredMotion()), \
                        patch('safety_vla.pipeline.load_policy', return_value=SameMotionPolicy()):
                    run_collection(args, C)
                if mode == 'compare':
                    rates = analyze(args.plan, args.output, 100)
                    self.assertEqual(rates['routes']['prompt']['accepted'], 1)
                    self.assertEqual(rates['routes']['astra']['accepted'], 1)
                    self.assertEqual(rates['astra_minus_prompt_macro_delta_pp'], 0.)
                else:
                    rows = check_collection(args.output, TASKS, True, plan_path=args.plan)
                    self.assertEqual(len(rows), 1)


if __name__ == '__main__':
    unittest.main()
