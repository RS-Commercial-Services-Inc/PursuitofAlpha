PYTHON ?= python
SCAFFOLD_ROOT ?= /tmp/pursuitofalpha-scaffold

.PHONY: backtest entrypoints full scaffold scaffold-contract test train verify walk-forward evaluate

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

entrypoints:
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

verify: entrypoints scaffold-contract test
