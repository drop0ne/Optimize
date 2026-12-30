CC ?= cc
CXX ?= c++
CFLAGS ?= -O2
CXXFLAGS ?= -O2
PYTHON ?= python3
WARN = -Wall -Wextra -Wpedantic -Wconversion -Werror -ffp-contract=off -UNDEBUG
SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie
PROGRAMS = build/check-c build/check-cpp build/ex-c build/ex-cpp

.PHONY: all test normal bench sanitize clean
all: $(PROGRAMS)

build:
	mkdir -p build

build/check-c: tests/check.c tests/trials.h c/optimize.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 -Ic $< $(LDFLAGS) -lm -o $@

build/check-cpp: tests/check.cpp tests/trials.h cpp/optimize.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 -Icpp $< $(LDFLAGS) -o $@

build/ex-c: examples/quadratic.c c/optimize.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 -Ic $< $(LDFLAGS) -lm -o $@

build/ex-cpp: examples/quadratic.cpp cpp/optimize.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 -Icpp $< $(LDFLAGS) -o $@

test: normal sanitize

normal: all
	build/ex-c
	build/ex-cpp
	PYTHONPATH=python $(PYTHON) -B examples/quadratic.py
	PYTHONPATH=python $(PYTHON) -B tests/check.py

bench: all
	PYTHONPATH=python $(PYTHON) -B tests/check.py --bench

build/san-c: tests/check.c tests/trials.h c/optimize.h | build
	$(CC) $(CPPFLAGS) $(SAN) $(WARN) -std=c11 -Ic $< $(LDFLAGS) -lm -o $@

build/san-cpp: tests/check.cpp tests/trials.h cpp/optimize.hpp | build
	$(CXX) $(CPPFLAGS) $(SAN) $(WARN) -std=c++17 -Icpp $< $(LDFLAGS) -o $@

sanitize: build/san-c build/san-cpp
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 PYTHONPATH=python $(PYTHON) -B tests/check.py --sanitize

clean:
	$(RM) $(PROGRAMS) build/san-c build/san-cpp
