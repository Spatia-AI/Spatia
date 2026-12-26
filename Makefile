CC          := $(shell command -v gcc || command -v clang || command -v cc)
AR           = ar
ARFLAGS      = rcs
LIBNAME      = libspatia.a

DESTDIR     := lib
CFLAGS      := -O2 -std=c11 -Wall -Wextra -MMD -MP
PREFIX      ?= $(or $(MINGW_PREFIX),/usr/local)

INCLUDE_DIR  = include
SRC_DIR      = src
OBJ_DIR      = obj

REAL        ?= double

# With make THREADS=1 the work runs on all cores through OpenMP, or on as many
# as OMP_NUM_THREADS says. The results do not depend on the number of threads,
# but they differ in the last digits from a build without THREADS.
THREADS     ?= 0
ifeq ($(THREADS),1)
   CFLAGS  += -fopenmp
   OPENMP   = -fopenmp
endif

# With make FAST=1 the compiler may change the order of additions and use the
# vector instructions of this processor, and the programs may not run on an
# older processor. The files of the models stay the same. The results differ
# from a build without FAST in the last digits, and training of
# r1:235:64:256:16 was about 1.2 times faster. Other flags can be given in
# SPEED, for example make THREADS=1 SPEED="-O3 -march=native".
FAST        ?= 0
ifeq ($(FAST),1)
   SPEED   ?= -O3 -march=native -ffast-math
endif
CFLAGS      += $(SPEED)

# The version of the code shown in printouts. It is the beginning of the SHA-256
# sum of all code files.
VERSION     := $(shell export LC_ALL=C; cat Makefile $(INCLUDE_DIR)/*.h $(SRC_DIR)/*.c tools/*.c cuda/*.cu | sha256sum | cut -c1-12)

SOURCES = $(wildcard $(SRC_DIR)/*.c)
OBJECTS = $(addprefix $(OBJ_DIR)/,$(notdir $(SOURCES:.c=.o)))
vpath %.c $(SRC_DIR)

ifneq ($(findstring _NT,$(shell uname -s)),)
   EXE = .exe
endif

all: directories $(DESTDIR)/$(LIBNAME) bin/lm-train$(EXE) bin/lm-eval$(EXE) bin/lm-scale$(EXE)

directories:
	@mkdir -p $(OBJ_DIR)
	@mkdir -p $(DESTDIR)

$(OBJ_DIR)/%.o: %.c $(OBJ_DIR)/real
	$(CC) $(CFLAGS) -DREAL=$(REAL) -I$(INCLUDE_DIR) -c $< -o $@

$(OBJ_DIR)/real: FORCE
	@mkdir -p $(OBJ_DIR)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(REAL) THREADS=$(THREADS) SPEED=$(SPEED)" ]; then echo "$(REAL) THREADS=$(THREADS) SPEED=$(SPEED)" > $@; fi

$(OBJ_DIR)/version.o: CFLAGS += -DBN_CODE='"$(VERSION)"'
$(OBJ_DIR)/version.o: $(OBJ_DIR)/version

$(OBJ_DIR)/version: FORCE
	@mkdir -p $(OBJ_DIR)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(VERSION)" ]; then echo $(VERSION) > $@; fi

$(DESTDIR)/$(LIBNAME): $(OBJECTS)
	rm -f $@
	$(AR) $(ARFLAGS) $@ $(OBJECTS)

# The programs are built with the same THREADS and SPEED as the library. When
# THREADS, SPEED or REAL is changed, everything is built again.
#
#    bin/lm-train text model size steps [seed [rate [dictionary [window [batch [dropout [decay]]]]]]]
#       trains a language model
#    bin/lm-eval text dictionary window model [model ...]
#       scores language models on a text in bits per byte
#    bin/lm-scale model directory factor [factor ...]
#       writes copies of a model with the scores multiplied by a factor
bin/%$(EXE): tools/%.c $(DESTDIR)/$(LIBNAME)
	@mkdir -p bin
	$(CC) -O2 -std=c11 -Wall -Wextra $(OPENMP) $(SPEED) -DREAL=$(REAL) -I$(INCLUDE_DIR) $< -o $@ -L$(DESTDIR) -lspatia -lm

# make cuda builds all programs with REAL=float and THREADS=1, and also
# bin/lm-train-cuda, which computes the windows of every step on a graphics card
# (cuda/lm-train.cu) and takes the same arguments as bin/lm-train. It needs nvcc
# and cuBLAS. With -arch=native the code is made for the card of this computer.
NVCC        ?= nvcc
NVFLAGS     ?= -O2 -arch=native

cuda:
	$(MAKE) REAL=float THREADS=1 all
	$(NVCC) $(NVFLAGS) -DREAL=float -I$(INCLUDE_DIR) -c cuda/lm-train.cu -o $(OBJ_DIR)/lm-train-cuda.o
	$(CC) -O2 -std=c11 -Wall -Wextra -fopenmp -DREAL=float -DBN_CUDA -I$(INCLUDE_DIR) -c tools/lm-train.c -o $(OBJ_DIR)/lm-train-main.o
	$(NVCC) $(NVFLAGS) $(OBJ_DIR)/lm-train-main.o $(OBJ_DIR)/lm-train-cuda.o -o bin/lm-train-cuda -L$(DESTDIR) -lspatia -lcublas -Xcompiler -fopenmp -lm

clean:
	@rm -rf $(OBJ_DIR) $(DESTDIR) bin

install: all
	install -d $(PREFIX)/lib $(PREFIX)/include
	install -m 644 $(DESTDIR)/$(LIBNAME) $(PREFIX)/lib
	install -m 644 $(INCLUDE_DIR)/*.h $(PREFIX)/include

-include $(OBJECTS:.o=.d)

.PHONY: all cuda clean install directories FORCE
