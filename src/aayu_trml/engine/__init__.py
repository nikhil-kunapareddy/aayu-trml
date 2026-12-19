"""The numbers: loading a Zepp export and computing every KPI and chart series.

Copied from the Aayu Mac app's backend (github.com/nikhil-kunapareddy/aayu,
``backend/aayu_backend`` at 5c732e6) so the terminal shows exactly the same
sleep score, bio age and averages. Only the imports differ, plus one generic
in series.py written with ``TypeVar`` so it runs on Python 3.11. Keep the maths
in step with that repo: a fix in one belongs in the other. Nothing in this
package draws anything.
"""
