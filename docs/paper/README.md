# Paper log
`decisions.jsonl` gets one line a month from `tools/paper/monthly.sh`, within 10 days of the month-end, holding the rankings of the
champion and two challengers. Lines are never edited or back-filled: the commit date shows each ranking existed before its outcome.
`REPORT.md` is rewritten at least weekly.

`reviews/` holds one review a month by Claude, from the second decision on. It gets the month's facts as text and has no tools. It explains what made and
lost money, says how unusual the month was, and names possible data faults. Numbers it can't have read in the facts are listed at the top.
`proposals/` holds at most one test plan a quarter, and none in the first three months. Nothing runs from it: a plan counts only when Ankit approves it
and it is committed as a `docs/research/PREREG_*.md`. The reviewer can't change settings, the champion or the log.

This is a personal research log of rules being tested on paper. It is not investment advice or a recommendation.
