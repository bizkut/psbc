DESTDIR=/usr/local
BINDIR=/bin

SHARED_FLAGS=-Iinclude/ -Isrc/ -Isrc/amd -Isrc/amd/common -Isrc/amd/compiler -Isrc/amd/vulkan -Isrc/compiler -Isrc/compiler/nir -Isrc/gallium/include -Isrc/mesa -Isrc/util -D_XOPEN_SOURCE=501 -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_PTHREAD=1

CC=cc
CXX=c++
LD=c++
PYTHON=python3
CFLAGS=-std=gnu11 -Wall -O2 -g $(SHARED_FLAGS)
CXXFLAGS=-std=c++17 -Wall -O2 -g $(SHARED_FLAGS)
LDFLAGS=-lm
