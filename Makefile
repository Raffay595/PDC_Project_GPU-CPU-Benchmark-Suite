NVCC    ?= nvcc
ARCH    ?= native
OMPFLAG ?= -fopenmp
NVFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler $(OMPFLAG)

SRCS    := $(wildcard *.cu)
TARGETS := $(SRCS:.cu=)

all: $(TARGETS)

%: %.cu common.h
	$(NVCC) $(NVFLAGS) $< -o $@

clean:
	rm -f $(TARGETS)

.PHONY: all clean
