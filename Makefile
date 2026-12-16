PYTHON ?= python3
THREADS ?= 2
ifeq ($(shell uname -s),Darwin)
OMP_PREFIX ?= $(shell brew --prefix libomp)
OMP_FLAGS = -isysroot $(shell xcrun --show-sdk-path) -isystem $(shell xcrun --show-sdk-path)/usr/include/c++/v1 -Xpreprocessor -fopenmp -I$(OMP_PREFIX)/include -L$(OMP_PREFIX)/lib -Wl,-rpath,$(OMP_PREFIX)/lib -lomp
else
OMP_FLAGS = -fopenmp
endif

.PHONY: openmp test compare
openmp: build/chunk
build/chunk: native/chunk.cpp
	mkdir -p build
	$(CXX) -O3 -std=c++17 $< -o $@ $(OMP_FLAGS)

test: openmp
	$(PYTHON) -m unittest discover -v

compare: openmp
	$(PYTHON) compare.py --threads $(THREADS)

.PHONY: viewer
viewer:
	$(PYTHON) -m streamlit run secure_rag/viewer/app.py

build/encode: native/encode.cpp
	mkdir -p build
	$(CXX) -O3 -std=c++17 $< -o $@ $(OMP_FLAGS)
