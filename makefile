all: client server

# --- Optional: CNN-based client (C++ + embedded Python via pybind11) ---
#
# This target is NOT included in `all` to avoid breaking builds on machines
# without Python dev headers/libraries.
#
# Typical usage (WSL/Linux):
#   make cnnClient
#
# If python3-config is missing or you need a specific Python:
#   make cnnClient PYTHON=python3.11

PYTHON ?= python3

# Use --embed when available (Python 3.8+). Fall back to plain --ldflags.
PY_LDFLAGS := $(shell $(PYTHON)-config --ldflags --embed 2>/dev/null || $(PYTHON)-config --ldflags 2>/dev/null)
PY_INCLUDES := $(shell $(PYTHON)-config --includes 2>/dev/null)

# pybind11 provides include flags (preferred). If unavailable, you can set PYBIND11_INCLUDES manually.
PYBIND11_INCLUDES ?= $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null)

CXX ?= g++
CXXFLAGS ?= -O3 -Wall

guiServer: board comm gameServer guiServer.h global.h
	gcc -o guiServer guiServer.c board.o comm.o gameServer.o `pkg-config --libs --cflags gtk+-2.0`

client: client.c board comm global.h
	gcc -o client client.c board.o comm.o -O3 -Wall

server: server.c board comm gameServer global.h
	gcc -o server server.c board.o comm.o gameServer.o -O3 -Wall

cnnClient: cnn_client/cnnClient.cpp board comm global.h
	$(CXX) -o cnnClient cnn_client/cnnClient.cpp board.o comm.o $(CXXFLAGS) -I. $(PYBIND11_INCLUDES) $(PY_INCLUDES) $(PY_LDFLAGS)

comm: comm.c comm.h global.h board move.h
	gcc -c comm.c -O3 -Wall

board: board.c board.h move.h global.h
	gcc -c board.c -O3 -Wall

gameServer: gameServer.c gameServer.h board.h move.h global.h
	gcc -c gameServer.c -O3 -Wall

clean:
	rm -f *.o client server cnnClient
