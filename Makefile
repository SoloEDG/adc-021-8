PYTHON ?= python3
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
.PHONY: check demo bench partition-demo partition-check
check:
	$(PYTHON) -m compileall -q contrastive tests benchmarks
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) -m contrastive --pairs 17 --workers 3 --batch 11 --steps 2
bench:
	$(PYTHON) benchmarks/run.py
partition-demo:
	$(PYTHON) -m contrastive.partition_cli --pairs 33 --workers 4 --hidden 32 --embedding 8 --steps 2 --batch 33
partition-check:
	$(PYTHON) benchmarks/acceptance_partition.py
