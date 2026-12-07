OUT ?= outputs
PAPER ?= papers/example
LANG ?= en

.PHONY: setup test run clean

setup:
	python -m pip install -r requirements.txt

test:
	python -m pytest -q

run:
	python review.py "$(PAPER)" --out "$(OUT)" --lang "$(LANG)"

clean:
	python -c "import shutil, pathlib; shutil.rmtree('outputs', ignore_errors=True)"
