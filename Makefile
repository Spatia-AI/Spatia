# Spatia: the library lib/libspatia.a. The programs are built by tools/Makefile
# and the window by desktop/Makefile, both after the library
#
#    make            builds the library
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
#    PREFIX=...      where make install copies to
#
# When REAL, THREADS or SPEED is changed, everything is built again.

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

REAL    ?= double
THREADS ?= 0
FAST    ?= 0
PREFIX  ?= $(or $(MINGW_PREFIX),/usr/local)

ifeq ($(THREADS),1)
   OPENMP = -fopenmp
endif

ifeq ($(FAST),1)
   SPEED ?= -O3 -march=native -ffast-math
endif

# ---------------------------------------------------------------------------
# Compiler and flags
# ---------------------------------------------------------------------------

CC      := $(shell command -v gcc || command -v clang || command -v cc)
AR       = ar
CFLAGS  := -O2 -std=c11 -Wall -Wextra

# How this build was asked for. The same line is kept in obj/real, where
# tools/Makefile and desktop/Makefile read it.
BUILD    = $(REAL) THREADS=$(THREADS) SPEED=$(SPEED)
OPTIONS  = $(OPENMP) $(SPEED) -DREAL=$(REAL) -Iinclude

# The version of the code shown in printouts: the beginning of the SHA-256 sum
# of all code files. The ends of lines are counted as on Linux, so the same code
# gives the same version also when a file has the line ends of Windows.
VERSION := $(shell export LC_ALL=C; cat Makefile include/*.h src/*.c tools/*.c cuda/*.cu | tr -d '\r' | sha256sum | cut -c1-12)

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

LIBRARY  = lib/libspatia.a
OBJECTS  = $(patsubst src/%.c,obj/%.o,$(wildcard src/*.c))

# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

all: $(LIBRARY)

$(LIBRARY): $(OBJECTS)
	@mkdir -p lib
	rm -f $@
	$(AR) rcs $@ $(OBJECTS)

obj/%.o: src/%.c obj/real
	$(CC) $(CFLAGS) -MMD -MP $(OPTIONS) -c $< -o $@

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

install: all
	install -d $(PREFIX)/lib $(PREFIX)/include
	install -m 644 $(LIBRARY) $(PREFIX)/lib
	install -m 644 include/*.h $(PREFIX)/include

clean:
	@rm -rf obj lib bin

-include $(OBJECTS:.o=.d)

.PHONY: all install clean FORCE
