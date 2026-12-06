PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: run test bench data docker clean

# ONE COMMAND: create pinned venv, run full test-suite, run the end-to-end demo (~1 min total)
run: $(VENV)/.ok
	$(BIN)/python -m pytest -q
	PYTHONPATH=src $(BIN)/python -m yubi_bonds demo

$(VENV)/.ok: requirements.txt
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --no-cache-dir -r requirements.txt
	touch $@

test: $(VENV)/.ok
	$(BIN)/python -m pytest -q

bench: $(VENV)/.ok
	PYTHONPATH=src $(BIN)/python scripts/benchmark.py --n 100000

data:
	$(PY) scripts/generate_data.py

docker:
	docker build -t yubi-bonds . && docker run --rm yubi-bonds

clean:
	rm -rf $(VENV) out .pytest_cache .hypothesis
