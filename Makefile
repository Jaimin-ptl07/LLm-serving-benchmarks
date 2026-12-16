.PHONY: install test lint smoke report
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check src tests
smoke:   ## whole pipeline against the simulated server, no GPU
	llmbench run 01 --profile tiny --runtime mock --port 18080 --set load.levels=[1,8,32] --set workload.output_len=32
	llmbench report --results-dir results/_mock
report:
	llmbench report
