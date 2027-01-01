# Spatia: the programs in bin, one for every .c file of this folder
#
#    make            builds the programs, for example bin/lm-train from lm-train.c
#    make cuda       builds the library and the programs with REAL=float
#                    THREADS=1, and also bin/lm-train-cuda and bin/lm-eval-cuda
#                    for an NVIDIA card. It needs nvcc and cuBLAS
#
# The library has to be built first, with make in the folder above. Every
# program lists its arguments when it is run without them.
#
#    NVFLAGS="..."   flags of nvcc. With -arch=native the code is made for the
#                    card of this computer

CC      := $(shell command -v gcc || command -v clang || command -v cc)
CFLAGS  := -O2 -std=c11 -Wall -Wextra
NVCC    ?= nvcc
NVFLAGS ?= -O2 -arch=native

# How the library was built is written in the file real in the folder obj: first
# the type of the numbers, then THREADS, then the flags of speed. The programs
# have to be built in the same way, so all of it is taken from that file and a
# plain make is enough.
BUILT   := $(shell cat ../obj/real 2>/dev/null)
REAL    ?= $(or $(firstword $(BUILT)),double)
SPEED   ?= $(patsubst SPEED=%,%,$(wordlist 3,$(words $(BUILT)),$(BUILT)))

ifneq ($(findstring THREADS=1,$(BUILT)),)
   OPENMP = -fopenmp
endif

ifneq ($(findstring _NT,$(shell uname -s)),)
   EXE = .exe
endif

OPTIONS  = $(OPENMP) $(SPEED) -DREAL=$(REAL) -I../include

# The programs of the card are always float with OpenMP, whatever the options.
CUDA_C   = $(CFLAGS) -fopenmp -DREAL=float -DBN_CUDA -I../include
CUDA_LD  = -L../lib -lspatia -lcublas -Xcompiler -fopenmp -lm

PROGRAMS = $(patsubst %.c,../bin/%$(EXE),$(wildcard *.c))

all: $(PROGRAMS)

../bin/%$(EXE): %.c ../lib/libspatia.a
	@mkdir -p ../bin
	$(CC) $(CFLAGS) $(OPTIONS) $< -o $@ -L../lib -lspatia -lm

# The library is built again first, and the programs in a new make, which reads
# how it was built.
cuda:
	$(MAKE) -C .. REAL=float THREADS=1
	$(MAKE) all
	$(NVCC) $(NVFLAGS) -DREAL=float -I../include -c ../cuda/lm-train.cu -o ../obj/lm-train-cuda.o
	$(CC) $(CUDA_C) -c lm-train.c -o ../obj/lm-train-main.o
	$(NVCC) $(NVFLAGS) ../obj/lm-train-main.o ../obj/lm-train-cuda.o -o ../bin/lm-train-cuda $(CUDA_LD)
	$(CC) $(CUDA_C) -c lm-eval.c -o ../obj/lm-eval-main.o
	$(NVCC) $(NVFLAGS) ../obj/lm-eval-main.o ../obj/lm-train-cuda.o -o ../bin/lm-eval-cuda $(CUDA_LD)

.PHONY: all cuda
