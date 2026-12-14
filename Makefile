NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
NVCCFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: pknot_gpu

pknot_gpu: pknot_gpu.cu
	$(NVCC) $(NVCCFLAGS) pknot_gpu.cu -o pknot_gpu

clean:
	rm -f pknot_gpu *.bin
