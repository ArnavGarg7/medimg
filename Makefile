PY ?= python

.PHONY: install test train results web clean

install:  ## the package and its test tools
	$(PY) -m pip install -e ".[dev]"
test:     ## Python and web tests
	$(PY) -m pytest -q
	cd web && npm test
train:    ## download, prepare, train, calibrate, export
	$(PY) -m medimg.triage all
results:  ## rewrite the tables in README.md and docs/RESULTS.md
	$(PY) scripts/render_results.py
web:      ## package the model, then build the site into web/build
	$(PY) -m medimg.triage web
	cd web && npm ci && npm run build
clean:    ## generated output only; never touches data/ or runs/
	rm -rf out web/build web/.svelte-kit src/*.egg-info .pytest_cache
