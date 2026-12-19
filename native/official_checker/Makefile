CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fno-fast-math -ffp-contract=off -fopenmp
LDLIBS = -lmpfr -lgmp
PYTHON ?= python3

checker: checker.cpp unicode_tables.h
	$(CXX) $(CXXFLAGS) $< $(LDLIBS) -o $@

test: checker
	$(PYTHON) -m unittest -v test_native.py

sanitize:
	$(CXX) -O1 -g -std=c++17 -fno-fast-math -ffp-contract=off -fopenmp -fsanitize=address,undefined checker.cpp $(LDLIBS) -o checker-sanitize

.PHONY: test sanitize
