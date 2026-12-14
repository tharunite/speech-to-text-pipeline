PY ?= python3
MODEL ?= base.en

install:
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest -q tests

samples:
	$(PY) scripts/make_conditions.py
	$(PY) scripts/build_long_sample.py

demo:
	$(PY) -m stt.cli samples/audio/jfk.flac --outdir results/demo

long:
	$(PY) -m stt.cli samples/audio/long-mixed.wav --outdir results/long

eval:
	$(PY) scripts/evaluate.py --model $(MODEL) --conditions clean,noise10db,telephone --bootstrap 2000

compare:
	$(PY) scripts/compare_chunking.py $(MODEL)
	$(PY) scripts/sweep_chunk_target.py $(MODEL) 15,30,60

.PHONY: install test samples demo long eval compare
