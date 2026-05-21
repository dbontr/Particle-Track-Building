PYTHON ?= python3
PIP := $(PYTHON) -m pip
FORMAT_PATHS := tests bench trackml_reco/main.py trackml_reco/__init__.py trackml_reco/app trackml_reco/config trackml_reco/optimization trackml_reco/track_builder.py trackml_reco/parallel_track_builder.py trackml_reco/branchers/base.py trackml_reco/branchers/ekf_math.py trackml_reco/branchers/gating.py trackml_reco/branchers/geometry.py trackml_reco/branchers/brancher.py trackml_reco/branchers/hungarian.py trackml_reco/branchers/template_brancher.py setup.py

.PHONY: install install-dev install-speed install-docs format format-check lint typecheck test check validate bench bench-quick bench-check profile-hotspots docs package-check audit

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -e ".[dev]"

install-speed:
	$(PIP) install -r requirements-speed.txt

install-docs:
	$(PIP) install -r requirements-docs.txt

format:
	$(PYTHON) -m black $(FORMAT_PATHS)

format-check:
	$(PYTHON) -m black --check $(FORMAT_PATHS)

lint:
	$(PYTHON) -m ruff check trackml_reco tests

typecheck:
	$(PYTHON) -m mypy tests

test:
	$(PYTHON) -m pytest --no-cov
	@set +e; \
	$(PYTHON) -m pytest; \
	code=$$?; \
	if [ $$code -ne 0 ] && [ $$code -ne 138 ] && [ $$code -ne 139 ]; then exit $$code; fi; \
	$(PYTHON) -m coverage report --fail-under=60

check: lint typecheck test

validate:
	$(PYTHON) -m validation.run --strict

bench:
	$(PYTHON) -m bench.run --strict

bench-quick:
	$(PYTHON) -m bench.run --quick

bench-check:
	$(PYTHON) -m bench.run --quick --strict

profile-hotspots:
	$(PYTHON) -m bench.profile_hotspots --scenario all --repeats 300

docs:
	$(PYTHON) -m mkdocs build --strict

package-check:
	$(PYTHON) -m build
	$(PYTHON) -m twine check dist/*

audit:
	$(PYTHON) -m pip_audit -r requirements.txt
