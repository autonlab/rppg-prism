.PHONY: help install install-dev test clean

PYTHON ?= python3

help:
	@echo "Targets:"
	@echo "  make install      Install the package"
	@echo "  make install-dev  Install the package with test dependencies"
	@echo "  make test         Run public tests"
	@echo "  make clean        Remove local build and test artifacts"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e .[dev]

test:
	$(PYTHON) -m pytest prism/analysis/tests prism/models/misc/tests tests

clean:
	rm -rf build dist *.egg-info .pytest_cache
