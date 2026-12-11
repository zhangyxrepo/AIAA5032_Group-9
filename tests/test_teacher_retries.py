"""Provider failures, resumable requests and receipt provenance."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

from safety_vla.io import load_json, sha256, write_json
from safety_vla.pipeline import run_collection
from safety_vla.teacher_api import generate
from safety_vla.teacher_exchange import audit, verify_complete
from safety_vla.teacher_recovery import abandon
from test_integrity import make_fixture
from test_recovery import C, fake_provider


class TeacherRetryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan, self.args = make_fixture(self.root, 'compare', generate_responses=False)
        self.attempt = next(r['attempt_id'] for r in self.plan if r['route'] == 'astra')
        self.receipt = self.args.responses / (self.attempt + '.json')

    def request(self, call, *, retry=False, limit=1, key='fixture-key'):
        return generate(self.plan, self.args.requests, self.args.responses, model='fixture-model',
                        endpoint='https://example.invalid/v1/responses', key=key, max_requests=limit,
                        retry_provider_errors=retry, call=call)

    def verify(self):
        return verify_complete(self.plan, self.args.requests, self.args.responses)

    def test_invalid_endpoint_is_rejected_before_saving_provider_settings(self):
        unused = Mock()
        with self.assertRaisesRegex(ValueError, 'HTTPS endpoint'):
            generate(self.plan, self.args.requests, self.args.responses, model='fixture-model',
                     endpoint='https://example.invalid/?key=fixture', key='fixture', max_requests=1, call=unused)
        unused.assert_not_called()
        self.assertEqual(list(self.args.responses.rglob('*.json')), [])

    def test_last_auth_failure_pauses_and_retries_the_same_request(self):
        denied = Mock(side_effect=HTTPError('https://example.invalid', 401, 'denied', {}, None))
        first = self.request(denied)
        self.assertEqual(first['completed_attempts'], 0)
        self.assertEqual(first['unresolved_provider_errors'], [self.attempt])
        self.assertFalse(first['complete'])
        failure_bytes = self.receipt.read_bytes()
        failure_hash = sha256(self.receipt)
        with self.assertRaisesRegex(ValueError, 'unresolved provider failure'):
            self.verify()
        with self.assertRaisesRegex(ValueError, 'unresolved provider failure'):
            run_collection(self.args, C)
        self.assertFalse(self.args.output.exists())
        rows, _ = audit(self.plan, self.args.requests, self.args.responses, .05, 20)
        self.assertEqual(rows[0]['status'], 'provider_error')

        success = Mock(side_effect=fake_provider)
        for retry, limit in [(False, 2), (True, 0)]:
            result = self.request(success, retry=retry, limit=limit, key='replacement-key')
            self.assertFalse(result['complete'])
            self.assertEqual(result['new_provider_calls'], 0)
        success.assert_not_called()
        result = self.request(success, retry=True, key='replacement-key')
        self.assertTrue(result['complete'])
        self.assertEqual(result['new_provider_calls'], 1)
        self.assertEqual(result['completed_attempts'], 1)
        self.assertEqual(result['unresolved_provider_errors'], [])
        self.assertEqual(result['all_recorded_statuses'], {'received': 1})
        self.assertEqual(success.call_args.args[1], 'replacement-key')
        self.assertEqual(success.call_args.args[3]['attempt_id'], self.attempt)
        saved = load_json(self.receipt)
        self.assertEqual(saved['retry_of_sha256'], failure_hash)
        archived = self.args.responses / 'provider_failures' / self.attempt / (failure_hash + '.json')
        self.assertEqual(archived.read_bytes(), failure_bytes)
        self.assertEqual(self.verify(), 1)
        self.assertEqual(self.request(success, retry=True)['new_provider_calls'], 0)
        success.assert_called_once()
        for p in self.args.responses.rglob('*.json'):
            self.assertNotIn(b'replacement-key', p.read_bytes())
            self.assertNotIn(b'fixture-key', p.read_bytes())
        write_json(archived, {**load_json(archived), 'http_status': 403})
        with self.assertRaisesRegex(ValueError, 'history checksum'):
            self.verify()

    def test_repeated_failures_keep_their_history_and_do_not_repeat_completed_calls(self):
        self.plan, self.args = make_fixture(self.root / 'multiple', 'collect', generate_responses=False)
        attempts = [r['attempt_id'] for r in self.plan]
        first_reply = fake_provider()
        provider = Mock(side_effect=[first_reply, URLError('fixture timeout')])
        first = self.request(provider, limit=3)
        self.assertEqual(first['new_provider_calls'], 2)
        self.assertEqual(first['completed_attempts'], 1)
        self.assertEqual(first['unresolved_provider_errors'], [attempts[1]])
        path = self.args.responses / (attempts[1] + '.json')
        first_hash = sha256(path)
        denied = Mock(side_effect=HTTPError('https://example.invalid', 429, 'rate limited', {}, None))
        second = self.request(denied, retry=True, limit=3)
        self.assertEqual(second['new_provider_calls'], 1)
        self.assertFalse(second['complete'])
        second_hash = sha256(path)
        self.assertEqual(load_json(path)['retry_of_sha256'], first_hash)
        good = Mock(side_effect=fake_provider)
        limited = self.request(good, retry=True, limit=1)
        self.assertEqual(limited['all_recorded_statuses'], {'received': 2})
        self.assertFalse(limited['complete'])
        self.assertEqual(load_json(path)['retry_of_sha256'], second_hash)
        final = self.request(good)
        self.assertTrue(final['complete'])
        self.assertEqual([c.args[3]['attempt_id'] for c in good.call_args_list], attempts[1:])
        self.assertEqual(self.verify(), 3)

    def test_interrupted_retry_keeps_the_failure_and_blocks_another_call(self):
        self.request(Mock(side_effect=HTTPError('https://example.invalid', 403, 'denied', {}, None)))
        failure_hash = sha256(self.receipt)
        with self.assertRaises(KeyboardInterrupt):
            self.request(Mock(side_effect=KeyboardInterrupt()), retry=True)
        self.assertFalse(self.receipt.exists())
        pending = self.args.responses / 'pending' / self.receipt.name
        self.assertEqual(load_json(pending)['retry_of_sha256'], failure_hash)
        unused = Mock()
        with self.assertRaisesRegex(RuntimeError, 'prior call interrupted'):
            self.request(unused, retry=True)
        unused.assert_not_called()
        abandon(self.plan, self.args.requests, self.args.responses, self.attempt, 'fixture resolution')
        self.assertTrue(self.request(unused)['complete'])
        self.assertEqual(load_json(self.receipt)['retry_of_sha256'], failure_hash)
        self.assertEqual(self.verify(), 1)
        unused.assert_not_called()


if __name__ == '__main__':
    unittest.main()
