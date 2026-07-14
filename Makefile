.PHONY: install test data smoke pipeline pipeline-full

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

data:
	python -m neural_anneal.cli data --instances 50 --output data/generated

smoke:
	python -m neural_anneal.cli train --n 8 --steps 5 --batch-size 8 --output results/smoke

pipeline:
	python -m neural_anneal.cli pipeline --output results/cpu-pipeline --threads 4

pipeline-full:
	python -m neural_anneal.cli pipeline --output results/full-pipeline --profile full --threads 4
