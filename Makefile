.PHONY: install run test
install:
	pip install -e ".[dev]"
run:
	PYTHONPATH=src python -m speech_tax.run
test:
	pytest -q
