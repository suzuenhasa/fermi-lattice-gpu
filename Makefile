NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= sm_75

CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -pthread -I/usr/local/cuda/include
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler "-Wall -Wextra -pthread"
LDFLAGS   := -L/usr/local/cuda/lib64 -lcudart -lcublas -lcufft -lquadmath -pthread

all: fermi-lattice-gpu

build:
	mkdir -p build

build/lattice_prep.o: src/lattice_prep.cpp src/lattice_prep.hpp | build
	$(CXX) $(CXXFLAGS) -c src/lattice_prep.cpp -o $@

build/gpu_torus.o: src/gpu_torus.cu src/gpu_torus.hpp src/gpu_ozaki_htest.cuh src/gpu_htest.cuh src/df64.cuh src/lattice_prep.hpp | build
	$(NVCC) $(NVCCFLAGS) -c src/gpu_torus.cu -o $@

build/fermi_lattice.o: src/fermi_lattice.cu src/df64.cuh src/gpu_lattice_prep.cuh src/gpu_sieve.cuh src/gpu_htest.cuh src/gpu_ozaki_htest.cuh src/gpu_torus.hpp src/lattice_prep.hpp | build
	$(NVCC) $(NVCCFLAGS) -c src/fermi_lattice.cu -o $@

fermi-lattice-gpu: build/lattice_prep.o build/gpu_torus.o build/fermi_lattice.o
	$(CXX) $(CXXFLAGS) build/lattice_prep.o build/gpu_torus.o build/fermi_lattice.o -o $@ $(LDFLAGS)

clean:
	rm -rf build fermi-lattice-gpu

.PHONY: all clean
