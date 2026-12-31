PYTHON ?= python
SCAFFOLD_ROOT ?= /tmp/pursuitofalpha-scaffold

.PHONY: replay check-replay tables check-results sensitivity backtest entrypoints full scaffold scaffold-contract test train verify walk-forward evaluate

train:
	$(PYTHON) -m pipelines.train_pipeline

backtest:
	$(PYTHON) -m pipelines.backtest_pipeline

full:
	$(PYTHON) -m pipelines.full_pipeline

walk-forward:
	$(PYTHON) -m pipelines.walk_forward

evaluate:
	$(PYTHON) -m pipelines.evaluate_model

scaffold:
	$(PYTHON) project_scaffold.py --root "$(SCAFFOLD_ROOT)"

sensitivity:
	$(PYTHON) -m pipelines.sensitivity

tables:
	$(PYTHON) -m pipelines.reports

check-replay:
	$(PYTHON) -m pipelines.reports --check-replay

replay:
	@test -n "$(SNAPSHOT)" || { echo 'Set SNAPSHOT to your original local AAPL CSV.'; exit 2; }
	$(PYTHON) -m pipelines.full_pipeline --snapshot "$(SNAPSHOT)"
	$(PYTHON) -m pipelines.sensitivity
	$(PYTHON) -m pipelines.reports --check-replay

check-results:
	$(PYTHON) -m pipelines.reports --check

entrypoints:
	$(PYTHON) -m pipelines.reports --help >/dev/null
	$(PYTHON) -m pipelines.sensitivity --help >/dev/null
	$(PYTHON) -m pipelines.forward_v2 --help >/dev/null
	$(PYTHON) main.py --help >/dev/null
	$(PYTHON) -m pipelines.train_pipeline --help >/dev/null
	$(PYTHON) -m pipelines.backtest_pipeline --help >/dev/null
	$(PYTHON) -m pipelines.full_pipeline --help >/dev/null
	$(PYTHON) -m pipelines.walk_forward --help >/dev/null
	$(PYTHON) -m pipelines.evaluate_model --help >/dev/null
	$(PYTHON) project_scaffold.py --help >/dev/null

scaffold-contract:
	$(PYTHON) -m pytest tests/test_project_scaffold.py -q

test:
	$(PYTHON) -m pytest

verify: check-results entrypoints scaffold-contract test
