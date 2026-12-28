# Spatia: the library lib/libspatia.a and the programs in bin
#
#    make            builds the library, bin/lm-train, bin/lm-eval, bin/lm-scale, bin/lm-pack and bin/lm-tok
#    make cuda       builds all of it with REAL=float THREADS=1, and also
#                    bin/lm-train-cuda and bin/lm-eval-cuda for an NVIDIA card.
#                    It needs nvcc and cuBLAS
#    make install    copies the library and the header to PREFIX
#    make clean      removes the folders obj, lib and bin
#
# Options, as in make THREADS=1 REAL=float:
#
#    REAL=float      float32 in place of double
#    THREADS=1       OpenMP on all cores, or on as many as OMP_NUM_THREADS says.
#                    The results do not depend on the number of threads, but
#                    they differ in the last digits from a build without it
#    FAST=1          -O3 -march=native -ffast-math. The programs may not run on
#                    an older processor and the results differ in the last
#                    digits. The files of the models stay the same
#    SPEED="..."     other flags of speed in place of those of FAST
#    NVFLAGS="..."   flags of nvcc. With -arch=native the code is made for the
#                    card of this computer
#    PREFIX=...      where make install copies to
#
# When REAL, THREADS or SPEED is changed, everything is built again. Every
# program lists its arguments when it is run without them.

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

REAL    ?= double
THREADS ?= 0
FAST    ?= 0
NVCC    ?= nvcc
NVFLAGS ?= -O2 -arch=native
PREFIX  ?= $(or $(MINGW_PREFIX),/usr/local)

ifeq ($(THREADS),1)
   OPENMP = -fopenmp
endif

ifeq ($(FAST),1)
   SPEED ?= -O3 -march=native -ffast-math
endif

ifneq ($(findstring _NT,$(shell uname -s)),)
   EXE = .exe
endif

# ---------------------------------------------------------------------------
# Compiler and flags
# ---------------------------------------------------------------------------

CC      := $(shell command -v gcc || command -v clang || command -v cc)
AR       = ar
CFLAGS  := -O2 -std=c11 -Wall -Wextra

# How this build was asked for. The same line is kept in obj/real, where
# desktop/Makefile reads it.
BUILD    = $(REAL) THREADS=$(THREADS) SPEED=$(SPEED)
OPTIONS  = $(OPENMP) $(SPEED) -DREAL=$(REAL) -Iinclude

# The programs of the card are always float with OpenMP, whatever the options.
CUDA_C   = $(CFLAGS) -fopenmp -DREAL=float -DBN_CUDA -Iinclude
CUDA_LD  = -Llib -lspatia -lcublas -Xcompiler -fopenmp -lm

# The version of the code shown in printouts: the beginning of the SHA-256 sum
# of all code files. The ends of lines are counted as on Linux, so the same code
# gives the same version also when a file has the line ends of Windows.
VERSION := $(shell export LC_ALL=C; cat Makefile include/*.h src/*.c tools/*.c cuda/*.cu | tr -d '\r' | sha256sum | cut -c1-12)

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

LIBRARY  = lib/libspatia.a
OBJECTS  = $(patsubst src/%.c,obj/%.o,$(wildcard src/*.c))
PROGRAMS = bin/lm-train$(EXE) bin/lm-eval$(EXE) bin/lm-scale$(EXE) bin/lm-pack$(EXE) bin/lm-tok$(EXE)

# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

all: $(LIBRARY) $(PROGRAMS)

$(LIBRARY): $(OBJECTS)
	@mkdir -p lib
	rm -f $@
	$(AR) rcs $@ $(OBJECTS)

obj/%.o: src/%.c obj/real
	$(CC) $(CFLAGS) -MMD -MP $(OPTIONS) -c $< -o $@

bin/%$(EXE): tools/%.c $(LIBRARY)
	@mkdir -p bin
	$(CC) $(CFLAGS) $(OPTIONS) $< -o $@ -Llib -lspatia -lm

# obj/real and obj/version are written only when their text changes. Every
# object waits for obj/real, so a change of REAL, THREADS or SPEED builds
# everything again, and a change of the code builds version.o again.
obj/real: FORCE
	@mkdir -p obj
	@if [ "$$(cat $@ 2>/dev/null)" != "$(BUILD)" ]; then echo "$(BUILD)" > $@; fi

obj/version: FORCE
	@mkdir -p obj
	@if [ "$$(cat $@ 2>/dev/null)" != "$(VERSION)" ]; then echo $(VERSION) > $@; fi

obj/version.o: OPTIONS += -DBN_CODE='"$(VERSION)"'
obj/version.o: obj/version

cuda:
	$(MAKE) REAL=float THREADS=1 all
	$(NVCC) $(NVFLAGS) -DREAL=float -Iinclude -c cuda/lm-train.cu -o obj/lm-train-cuda.o
	$(CC) $(CUDA_C) -c tools/lm-train.c -o obj/lm-train-main.o
	$(NVCC) $(NVFLAGS) obj/lm-train-main.o obj/lm-train-cuda.o -o bin/lm-train-cuda $(CUDA_LD)
	$(CC) $(CUDA_C) -c tools/lm-eval.c -o obj/lm-eval-main.o
	$(NVCC) $(NVFLAGS) obj/lm-eval-main.o obj/lm-train-cuda.o -o bin/lm-eval-cuda $(CUDA_LD)

install: all
	install -d $(PREFIX)/lib $(PREFIX)/include
	install -m 644 $(LIBRARY) $(PREFIX)/lib
	install -m 644 include/*.h $(PREFIX)/include

clean:
	@rm -rf obj lib bin

-include $(OBJECTS:.o=.d)

.PHONY: all cuda install clean FORCE
