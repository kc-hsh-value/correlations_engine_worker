import os
import sys
import unittest
from unittest.mock import Mock, patch

with patch.dict(sys.modules, {"helpers.supabase_db": Mock()}):
    from helpers import x


@patch.dict(os.environ, {"X_POLL_PROVIDER": "blipbird", "BLIPBIRD_API_KEY": "new", "X_API_KEY": "old"}, clear=True)
@patch.object(x, "get_pollable_x_accounts")
@patch.object(x.requests, "get")
class PollTests(unittest.TestCase):
    def test_empty_subscriptions_do_not_start_paid_bootstrap(self, get, accounts):
        accounts.return_value = []
        self.assertEqual(x.fetch_recent_tweets_for_accounts(45), [])
        get.assert_not_called()

    def test_no_implicit_key_switch(self, get, accounts):
        del os.environ["BLIPBIRD_API_KEY"]
        self.assertEqual(x.fetch_recent_tweets_for_accounts(45), [])
        get.assert_not_called()

    def test_one_page_preserves_account_mapping(self, get, accounts):
        accounts.return_value = [{"handle": "news", "id": "a"}]
        get.return_value.status_code = 200
        get.return_value.is_redirect = False
        get.return_value.json.return_value = {
            "tweets": [{"id": "1"}], "has_next_page": True, "next_cursor": "more",
        }
        rows = x.fetch_recent_tweets_for_accounts(45)
        self.assertEqual(rows, [{"id": "1", "_x_account_id": "a", "_source_handle": "news"}])
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.args[0], x.BLIPBIRD_SEARCH)
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "new")
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
        self.assertIn("from:news since:", get.call_args.kwargs["params"]["query"])

    def test_legacy_shutdown_stops_the_entire_poll(self, get, accounts):
        del os.environ["X_POLL_PROVIDER"]
        accounts.return_value = [{"handle": "one"}, {"handle": "two"}]
        get.return_value.status_code = 410
        self.assertEqual(x.fetch_recent_tweets_for_accounts(45), [])
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "old")
