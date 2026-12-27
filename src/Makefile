CUDA_HOME ?= /usr/local/cuda
ARCH      ?= sm_90

interference: main.cu $(wildcard *.cuh)
	$(CUDA_HOME)/bin/nvcc -O2 -std=c++17 -arch=$(ARCH) main.cu -o $@ -lcuda -lcublasLt -lcublas

clean:
	rm -f interference

.PHONY: clean
