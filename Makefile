# On this Windows machine the command is `mingw32-make test`; on Kaggle it is `make test`.
PYTHON ?= python
export PYTHONPATH = src

.PHONY: test smoke

test:
	$(PYTHON) -m pytest

# S0: learn odd and even numbers. Takes under a minute on a laptop.
smoke:
	TRINITY_STAGE=S0 $(PYTHON) -m trinity.train
