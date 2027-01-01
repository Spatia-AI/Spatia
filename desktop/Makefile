CC     := $(shell command -v gcc || command -v clang || command -v cc)
CFLAGS := -O2 -std=c11 -Wall -Wextra
DESKTOP ?= ../../Spatia-desktop
LIBS    = -lm

# How the library was built is written in the file real in the folder obj: first
# the type of the numbers, then THREADS. The window has to be built with the same
# type, and when the library was built with threads, OpenMP is needed here too.
# Both are taken from that file, so a plain make is enough.
BUILT  := $(shell cat ../obj/real 2>/dev/null)
REAL   ?= $(or $(firstword $(BUILT)),double)

ifneq ($(findstring THREADS=1,$(BUILT)),)
   OPENMP = -fopenmp
endif

ifneq ($(findstring _NT,$(shell uname -s)),)
   EXE      = .exe
   GUI      = -mwindows
   WEBLIBS  = -lole32 -lshlwapi -luser32 -luuid -lm
   ICON     = spatia-icon.o
else ifeq ($(shell uname -s),Darwin)
   WEBLIBS  = -framework Cocoa -framework WebKit -lm
else
   WEBLIBS  = $(shell pkg-config --libs gtk4 webkitgtk-6.0) -lm
endif

PROGRAMS = $(patsubst %.c,%$(EXE),$(wildcard *.c))

all: $(PROGRAMS)

spatia$(EXE): spatia.c $(ICON) ../lib/libspatia.a $(DESKTOP)/lib/libspatia-desktop.a
	$(CC) $(CFLAGS) $(GUI) $(OPENMP) -DREAL=$(REAL) -I../include -I$(DESKTOP)/include $< $(ICON) -o $@ -L../lib -lspatia -L$(DESKTOP)/lib -lspatia-desktop -pthread $(WEBLIBS)

# On Windows the icon is built into the program.
spatia-icon.o: spatia.rc spatia.ico
	windres $< -o $@

%$(EXE): %.c ../lib/libspatia.a
	$(CC) $(CFLAGS) $(OPENMP) -DREAL=$(REAL) -I../include $< -o $@ -L../lib -lspatia $(LIBS)

.PHONY: all
