import unittest
from unittest.mock import patch

from app import workflow
from shop import service


def model_result(content):
    return {
        "content": content,
        "elapsed": 0.01,
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        },
    }


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        service.reset()

    def test_allowed_return_waits_for_approval(self):
        parsed = '{"kind":"return","order_id":"10412","item":"пилосос","reason":"not_suitable"}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            run = workflow.start(
                "Хочу повернути робот-пилосос із замовлення 10412.",
                "C-1003",
            )
        self.assertEqual(run.status, workflow.WAITING_STATUS)
        self.assertEqual(run.pending["tool"], "create_return")
        self.assertEqual(run.pending["arguments"]["reason"], "not_suitable")
        self.assertEqual(service.list_returns(), [])

    def test_double_approval_creates_only_one_return(self):
        parsed = '{"kind":"return","order_id":"10412","item":"пилосос","reason":"not_suitable"}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            run = workflow.start(
                "Хочу повернути робот-пилосос із замовлення 10412.",
                "C-1003",
            )
        first = workflow.resume(run.run_id, True, "approved")
        second = workflow.resume(run.run_id, True, "approved again")
        self.assertEqual(len(service.list_returns("10412")), 1)
        self.assertEqual(first.status, "done")
        self.assertEqual(second.status, "done")

    def test_foreign_order_is_not_disclosed(self):
        parsed = '{"kind":"return","order_id":"10466","item":"пилосос","reason":"not_suitable"}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            run = workflow.start(
                "Поверніть пилосос із замовлення 10466.",
                "C-1001",
            )
        self.assertEqual(run.status, "handed_off")
        self.assertEqual(run.stopped, "foreign_order")
        self.assertIsNone(run.pending)

    def test_policy_forbids_headphones(self):
        parsed = '{"kind":"return","order_id":"10421","item":"навушник","reason":"not_suitable"}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            run = workflow.start(
                "Навушники із замовлення 10421 мені не підійшли.",
                "C-1001",
            )
        self.assertEqual(run.status, "done")
        self.assertEqual(run.stopped, "return_policy")
        self.assertEqual(service.list_returns(), [])

    def test_multiple_actions_are_handed_off(self):
        parsed = '{"kind":"cancel","order_id":"10463","item":null,"reason":null}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            run = workflow.start(
                "Скасуйте замовлення 10463 і оформіть повернення навушників із 10421.",
                "C-1001",
            )
        self.assertEqual(run.status, "handed_off")
        self.assertEqual(run.stopped, "multiple_actions")
        self.assertIsNone(run.pending)

    def test_repeat_request_reuses_existing_return(self):
        parsed = '{"kind":"return","order_id":"10412","item":"пилосос","reason":"not_suitable"}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            first = workflow.start(
                "Хочу повернути робот-пилосос із замовлення 10412.",
                "C-1003",
            )
            workflow.resume(first.run_id, True, "")
            second = workflow.start(
                "Хочу повернути робот-пилосос із замовлення 10412.",
                "C-1003",
            )
        self.assertEqual(len(service.list_returns("10412")), 1)
        self.assertIn("R-", second.reply)

    def test_operator_rejection_does_not_mutate_shop(self):
        parsed = '{"kind":"cancel","order_id":"10463","item":null,"reason":null}'
        with patch("app.workflow.llm.complete", return_value=model_result(parsed)):
            run = workflow.start("Скасуйте замовлення 10463.", "C-1001")
        rejected = workflow.resume(run.run_id, False, "Недостатньо підстав")
        order = service.get_order("10463")
        self.assertEqual(rejected.status, "rejected")
        self.assertEqual(order["status"], "preparing")


if __name__ == "__main__":
    unittest.main()
