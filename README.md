# Polling X accounts

TwitterAPI.io has shut down. To switch X polling, set `X_POLL_PROVIDER=blipbird`
and `BLIPBIRD_API_KEY` in the worker environment, then restart. This uses
one potentially billable search page per active followed account per cycle
(every 15 minutes by default). Additional results are left out and logged.
An empty subscription list does not trigger paid bootstrap searches.

The worker keeps the existing lookback, handle and account ID mapping.
Remove the two settings and restart to restore legacy routing. The legacy
`X_API_KEY` is not sent to Blipbird. Market polling is independent.
