# Replication commands for How Granular Are Aggregate Fluctuations?
.DEFAULT_GOAL := all

PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib

.PHONY: all applications variations simulations empirical test test-fast test-numerical test-integration smoke check-results verify

all:
	$(PYTHON) run_replication.py

applications variations simulations empirical:
	$(PYTHON) run_replication.py $@

verify:
	$(PYTHON) verify_release.py

check-results:
	$(PYTHON) check_results.py

test:
	$(PYTHON) run_tests.py

test-fast test-numerical test-integration:
	$(PYTHON) run_tests.py $(patsubst test-%,%,$@)

smoke:
	$(PYTHON) smoke.py
