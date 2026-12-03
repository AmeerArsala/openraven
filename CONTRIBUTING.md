# Contributing

Issues and pull requests are welcome.

* `uv sync --extra transformer && uv run pytest` must pass. Set `OPENRAVEN_DATA` to an A-I-RAVEN directory to also run the real-data test.
* If a change touches the learner, include `uv run openraven eval` before and after (and on real data, if you have it), and update the README's table.
* The method is described in `docs/how-it-works.md` and in the page's last chapter. Keep them in step with the code.
* Don't commit dataset files. A-I-RAVEN is distributed by its authors.
