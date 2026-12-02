import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from app import budget, cache, costs, gateway
from app.main import app
from app.providers.base import Chunk, ProviderError, Request, Result
from app.providers import mock as mock_provider


class BudgetTests(unittest.TestCase):
    def test_corrupt_current_day_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            path.write_text("{invalid json", encoding="utf-8")
            with patch.object(budget, "BUDGET_FILE", str(path)):
                with self.assertRaises(RuntimeError):
                    budget.status()

    def test_missing_budget_state_starts_at_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            with patch.object(budget, "BUDGET_FILE", str(path)):
                self.assertEqual(budget.status()["spent"], 0)

    def test_reservations_prevent_parallel_overspend_and_settle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            with patch.object(budget, "BUDGET_FILE", str(path)), \
                    patch.object(budget, "DAILY_USD", 0.00001):
                first = budget.reserve(0.000006)
                with self.assertRaises(budget.BudgetExceeded):
                    budget.reserve(0.000006)
                budget.record(0.000004, first)
                second = budget.reserve(0.000006)
                budget.release(second)
                state = budget.status()
                self.assertAlmostEqual(state["spent"], 0.000004)
                self.assertEqual(state["reserved"], 0)


class CacheTests(unittest.TestCase):
    def test_corrupt_cache_state_is_reported_and_starts_cold(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            path.write_text("{invalid json", encoding="utf-8")
            with patch.object(cache, "CACHE_FILE", str(path)), \
                    patch.object(cache, "_entries", {}):
                with self.assertLogs("app.cache", level="WARNING") as captured:
                    cache._load()
                self.assertEqual(cache._entries, {})
        self.assertIn("cache.load_failed", captured.output[0])


class GatewayTests(unittest.TestCase):
    def setUp(self):
        with gateway._singleflight_lock:
            gateway._singleflight.clear()
        with cache._lock:
            self.old_entries = cache._entries
            cache._entries = {}

    def tearDown(self):
        with gateway._singleflight_lock:
            gateway._singleflight.clear()
        with cache._lock:
            cache._entries = self.old_entries

    @staticmethod
    def request(draft_id="d"):
        return Request(
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=8,
            temperature=0,
            model="test-model",
            metadata={
                "provider": "mock",
                "request_id": "sample-1",
                "http_request_id": "request-1",
                "draft_id": draft_id,
                "prompt_version": "test-v1",
            },
        )

    def test_partial_failure_is_not_retried(self):
        calls = []

        class PartialProvider:
            name = "mock"
            model = "test-model"

            def stream(self, _request):
                _ = _request
                calls.append(1)
                yield Chunk("partial")
                raise ProviderError("unavailable", "connection dropped", retryable=True)

        captured = []
        with patch.object(cache, "ENABLED", False), \
                patch.object(gateway, "PROVIDER", "mock"), \
                patch.object(gateway, "MAX_ATTEMPTS", 3), \
                patch.object(gateway, "TIMEOUT", 1), \
                patch.object(gateway, "IDLE_TIMEOUT", 1), \
                patch.object(gateway, "TOTAL_TIMEOUT", 2), \
                patch.object(gateway, "make_provider", return_value=PartialProvider()), \
                patch.object(budget, "reserve", return_value="reservation"), \
                patch.object(budget, "record") as record, \
                patch.object(budget, "release"):
            with self.assertRaises(ProviderError) as raised:
                gateway.generate(self.request(), captured.append, lambda _: None, lambda: False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(captured, ["partial"])
        self.assertFalse(raised.exception.retryable)
        record.assert_called_once()

    def test_retry_after_is_honored_without_jitter_or_backoff_cap(self):
        error = ProviderError("rate_limit", "retry", retryable=True, retry_after=12)
        with patch.object(gateway, "BACKOFF_MAX", 1), \
                patch.object(gateway.random, "uniform") as uniform:
            self.assertEqual(gateway._retry_delay(error, 2), 12)
        uniform.assert_not_called()

    def test_invalid_retry_after_uses_exponential_backoff(self):
        error = ProviderError("rate_limit", "retry", retryable=True, retry_after=float("nan"))
        with patch.object(gateway, "BACKOFF_BASE", 0.5), \
                patch.object(gateway, "BACKOFF_MAX", 4), \
                patch.object(gateway.random, "uniform", return_value=1.0):
            self.assertEqual(gateway._retry_delay(error, 3), 2.0)

    def test_idle_timeout_is_bounded_and_charged_as_an_estimate(self):
        class SlowProvider:
            name = "mock"
            model = "test-model"

            def stream(self, _request):
                _ = _request
                time.sleep(0.3)
                yield Chunk("late")

        with patch.object(cache, "ENABLED", False), \
                patch.object(gateway, "PROVIDER", "mock"), \
                patch.object(gateway, "MAX_ATTEMPTS", 1), \
                patch.object(gateway, "TIMEOUT", 0.5), \
                patch.object(gateway, "IDLE_TIMEOUT", 0.05), \
                patch.object(gateway, "TOTAL_TIMEOUT", 1), \
                patch.object(gateway, "make_provider", return_value=SlowProvider()), \
                patch.object(budget, "reserve", return_value="reservation"), \
                patch.object(budget, "record") as record, \
                patch.object(budget, "release"):
            started = time.perf_counter()
            with self.assertRaises(ProviderError) as raised:
                gateway.generate(self.request(), lambda _: None, lambda _: None, lambda: False)
        self.assertEqual(raised.exception.kind, "timeout")
        self.assertLess(time.perf_counter() - started, 0.2)
        record.assert_called_once()

    def test_attempt_timeout_is_bounded(self):
        class SlowProvider:
            name = "mock"
            model = "test-model"

            def stream(self, _request):
                _ = _request
                time.sleep(0.3)
                yield Chunk("late")

        with patch.object(cache, "ENABLED", False), \
                patch.object(gateway, "PROVIDER", "mock"), \
                patch.object(gateway, "MAX_ATTEMPTS", 1), \
                patch.object(gateway, "TIMEOUT", 0.05), \
                patch.object(gateway, "IDLE_TIMEOUT", 1), \
                patch.object(gateway, "TOTAL_TIMEOUT", 1), \
                patch.object(gateway, "make_provider", return_value=SlowProvider()), \
                patch.object(budget, "reserve", return_value="reservation"), \
                patch.object(budget, "record") as record, \
                patch.object(budget, "release"):
            started = time.perf_counter()
            with self.assertRaises(ProviderError) as raised:
                gateway.generate(self.request(), lambda _: None, lambda _: None, lambda: False)
        self.assertEqual(raised.exception.kind, "timeout")
        self.assertLess(time.perf_counter() - started, 0.2)
        record.assert_called_once()

    def test_simultaneous_identical_requests_share_one_provider_call(self):
        class SlowProvider:
            name = "mock"
            model = "test-model"

            def stream(self, _request):
                _ = _request
                calls.append(1)
                time.sleep(0.05)
                yield Chunk("answer")
                yield Chunk("", usage={"prompt_tokens": 1, "completion_tokens": 1})

        calls = []
        with patch.object(cache, "ENABLED", True), \
                patch.object(cache, "CACHE_FILE", ""), \
                patch.object(gateway, "PROVIDER", "mock"), \
                patch.object(gateway, "TOTAL_TIMEOUT", 2), \
                patch.object(gateway, "TIMEOUT", 1), \
                patch.object(gateway, "IDLE_TIMEOUT", 1), \
                patch.object(gateway, "make_provider", return_value=SlowProvider()), \
                patch.object(budget, "reserve", return_value="reservation"), \
                patch.object(budget, "record"), \
                patch.object(budget, "release"):
            with ThreadPoolExecutor(max_workers=5) as pool:
                results = list(pool.map(
                    lambda index: gateway.generate(
                        self.request(f"d{index}"), lambda _: None, lambda _: None, lambda: False
                    ),
                    range(5),
                ))
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(result.cached for result in results), 4)
        self.assertTrue(all(result.text == "answer" for result in results))

    def test_cache_hit_skips_provider_and_budget_reservation(self):
        cached = Result(
            text="cached answer",
            provider="mock",
            model="test-model",
            cached=True,
            cost=0,
            cache_savings=0.00001,
        )
        with patch.object(cache, "ENABLED", True), \
                patch.object(cache, "get", return_value=cached), \
                patch.object(gateway, "make_provider") as make_provider, \
                patch.object(budget, "reserve") as reserve:
            result = gateway.generate(
                self.request(), lambda _: None, lambda _: None, lambda: False
            )
        self.assertTrue(result.cached)
        self.assertEqual(result.text, "cached answer")
        make_provider.assert_not_called()
        reserve.assert_not_called()

    def test_fresh_request_bypasses_cache_read_and_write(self):
        class CountingProvider:
            name = "mock"
            model = "test-model"

            def stream(self, _request):
                _ = _request
                yield Chunk("fresh answer")
                yield Chunk("", usage={"prompt_tokens": 1, "completion_tokens": 1})

        request = self.request()
        request.metadata["fresh"] = True
        with patch.object(cache, "ENABLED", True), \
                patch.object(cache, "get") as cache_get, \
                patch.object(cache, "put") as cache_put, \
                patch.object(cache, "mark_bypassed") as mark_bypassed, \
                patch.object(gateway, "PROVIDER", "mock"), \
                patch.object(gateway, "TOTAL_TIMEOUT", 2), \
                patch.object(gateway, "TIMEOUT", 1), \
                patch.object(gateway, "IDLE_TIMEOUT", 1), \
                patch.object(gateway, "make_provider", return_value=CountingProvider()), \
                patch.object(budget, "reserve", return_value="reservation"), \
                patch.object(budget, "record"), \
                patch.object(budget, "release"):
            result = gateway.generate(request, lambda _: None, lambda _: None, lambda: False)
        self.assertEqual(result.text, "fresh answer")
        self.assertFalse(result.cached)
        cache_get.assert_not_called()
        cache_put.assert_not_called()
        mark_bypassed.assert_called_once()


class CostTests(unittest.TestCase):
    def test_budget_reservation_uses_the_selected_fallback_provider(self):
        request = GatewayTests.request()
        with patch.object(costs, "MOCK_BILLABLE", False):
            self.assertEqual(costs.upper_bound(request, provider="mock"), 0)
            self.assertGreater(costs.upper_bound(request, provider="openai"), 0)

    def test_missing_usage_is_marked_as_estimate_with_prompt_and_output(self):
        cost, estimated = costs.estimate(
            None, provider="openai", text="answer", prompt_text="question"
        )
        self.assertTrue(estimated)
        self.assertGreater(cost, 0)

    def test_provider_usage_is_exact_and_accounts_for_cached_prompt_tokens(self):
        cost, estimated = costs.estimate({
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 40},
        }, provider="openai")
        expected = (60 * costs.PRICE_INPUT + 40 * costs.PRICE_CACHED_INPUT
                    + 20 * costs.PRICE_OUTPUT) / 1_000_000
        self.assertFalse(estimated)
        self.assertEqual(cost, round(expected, 6))


class ApiTests(unittest.TestCase):
    def test_validation_error_contains_correlated_request_id(self):
        from fastapi.testclient import TestClient

        response = TestClient(app).post(
            "/api/drafts",
            headers={"X-Request-ID": "test-request-123"},
            json={},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.headers["X-Request-ID"], "test-request-123")
        self.assertEqual(response.json()["error"]["request_id"], "test-request-123")

    def test_mock_draft_and_cached_repeat_complete_end_to_end(self):
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(gateway, "PROVIDER", "mock"), \
                patch.object(gateway, "FALLBACK", "none"), \
                patch.object(gateway, "TOTAL_TIMEOUT", 3), \
                patch.object(gateway, "TIMEOUT", 1), \
                patch.object(gateway, "IDLE_TIMEOUT", 1), \
                patch.object(mock_provider, "FIRST_DELAY_MS", 1), \
                patch.object(mock_provider, "DELAY_MS", 1), \
                patch.object(cache, "ENABLED", True), \
                patch.object(cache, "CACHE_FILE", ""), \
                patch.object(cache, "_entries", {}), \
                patch.object(budget, "BUDGET_FILE", str(Path(directory) / "budget.json")):
            client = TestClient(app)
            response = client.post("/api/drafts", json={
                "request_id": "d01", "client": "api-test", "fresh": False,
            })
            self.assertEqual(response.status_code, 202)
            request_id = response.headers["X-Request-ID"]
            draft_id = response.json()["draft_id"]
            deadline = time.perf_counter() + 3
            snapshot = response.json()
            while snapshot["status"] not in ("done", "failed") and time.perf_counter() < deadline:
                time.sleep(0.01)
                snapshot = client.get(f"/api/drafts/{draft_id}").json()
            self.assertEqual(snapshot["status"], "done")
            self.assertEqual(snapshot["request_id"], request_id)
            self.assertGreater(snapshot["cost"], 0)

            repeated = client.post("/api/drafts", json={
                "request_id": "d01", "client": "api-test", "fresh": False,
            })
            second_id = repeated.json()["draft_id"]
            deadline = time.perf_counter() + 1
            second = repeated.json()
            while second["status"] not in ("done", "failed") and time.perf_counter() < deadline:
                time.sleep(0.01)
                second = client.get(f"/api/drafts/{second_id}").json()
            self.assertEqual(second["status"], "done")
            self.assertTrue(second["cached"])
            self.assertEqual(second["cost"], 0)


if __name__ == "__main__":
    unittest.main()
