
.PHONY: run test benchmark

run:
	python -m src.market_maker.main

test:
	python -m unittest discover -s tests -v

benchmark:
	python benchmark.py
