"""Offline tests of the real request format and immutable checkpoint transport."""
import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import google_crc32c
from safety_vla.checkpoint_source import fetch_object
from safety_vla.teacher_client import check_connection, request_provider


class Reply(BytesIO):
    headers = {"x-request-id": "fixture-header"}


class ExternalInterfaceTests(unittest.TestCase):
    def test_projection_audit_selects_the_language_weights_in_exported_layouts(self):
        from safety_vla.audit_projection import attention_weight_key
        tail = "language_model.layers.3.self_attn.q_proj.weight"
        current = "paligemma_with_expert.paligemma.model."+tail
        flat = "paligemma_with_expert.paligemma."+tail
        expert = "paligemma_with_expert.gemma_expert.model."+tail
        for key in (current, flat):
            self.assertEqual(attention_weight_key([key, expert], 3, "q_proj"), key)
        with self.assertRaises(ValueError):
            attention_weight_key([current, flat], 3, "q_proj")
        with self.assertRaises(ValueError):
            attention_weight_key([expert], 3, "q_proj")

    def test_connection_and_generation_share_transport_contract(self):
        response = {"id":"fixture-response", "model":"fixture-model", "status":"completed",
                    "output":[{"type":"message","content":[{"type":"output_text","text":'{"waypoints":null}'}]}]}
        endpoint = "https://example.invalid/v1/responses"
        with patch("safety_vla.teacher_client.request.build_opener") as build:
            opener = build.return_value
            opener.open.return_value = Reply(json.dumps(response).encode())
            result = check_connection("fixture-model", "fixture-key", endpoint)
            req = opener.open.call_args.args[0]
            self.assertEqual((req.get_method(), req.full_url), ("POST", endpoint))
            self.assertEqual(req.get_header("Authorization"), "Bearer fixture-key")
            body = json.loads(req.data)
            self.assertEqual(body["text"]["format"]["type"], "json_object")
            self.assertFalse(body["store"])
            self.assertNotIn("fixture-key", json.dumps(body))
            self.assertEqual(result["response_id"], "fixture-response")
            self.assertNotIn("fixture-key", json.dumps(result))

    def test_unencrypted_or_credential_bearing_endpoints_rejected(self):
        endpoints = ["http://example.invalid", "https://fixture@sample.invalid", "https://example.invalid/?key=fixture"]
        with patch("safety_vla.teacher_client.request.build_opener") as opener:
            for url in endpoints:
                with self.subTest(url=url), self.assertRaises(ValueError):
                    request_provider(url, "fixture-key", "model", {}, 100, 5)
            opener.assert_not_called()

    def test_checkpoint_fetch_is_pinned_and_verified_before_reuse(self):
        blob = b"public weight fixture"
        crc = base64.b64encode(google_crc32c.Checksum(blob).digest()).decode()
        record = {"size":len(blob), "generation":"314", "crc32c":crc}
        with TemporaryDirectory() as temp, patch("safety_vla.checkpoint_source.urlopen") as open_url:
            root=Path(temp)
            open_url.return_value=BytesIO(blob)
            fetch_object(root, "fixture", "base/", "params/weights", record)
            self.assertIn("generation=314", open_url.call_args.args[0])
            self.assertEqual((root/"params/weights").read_bytes(), blob)
            fetch_object(root, "fixture", "base/", "params/weights", record)
            self.assertEqual(open_url.call_count, 1)
            (root/"params/weights").unlink()
            open_url.return_value=BytesIO(b"incorrect")
            with self.assertRaises(ValueError):
                fetch_object(root, "fixture", "base/", "params/weights", record)
            self.assertFalse((root/"params/weights").exists())
            self.assertFalse((root/"params/weights.partial").exists())


if __name__ == "__main__":
    unittest.main()
