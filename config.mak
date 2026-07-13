DESTDIR=/usr/local
BINDIR=/bin

GNM_INCLUDE?=../freegnm
VULKAN_INCLUDE?=../Vulkan-Headers/include
GL_INCLUDE?=../opengnm-psbc/include

SHARED_FLAGS=-Iinclude/ -I$(GNM_INCLUDE) -I$(VULKAN_INCLUDE) -I$(GL_INCLUDE) -Isrc/ -Isrc/amd -Isrc/amd/common -Isrc/amd/compiler -Isrc/amd/vulkan -Isrc/compiler -Isrc/compiler/nir -Isrc/gallium/include -Isrc/mesa -Isrc/util -D_XOPEN_SOURCE=501 -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_PTHREAD=1
ifeq ($(shell uname -s),Darwin)
SHARED_FLAGS+=-D_DARWIN_C_SOURCE -DNO_FORMAT_ASM
endif

CC=cc
CXX=c++
LD=c++
PYTHON=python3
CFLAGS=-std=gnu11 -Wall -O2 -g $(SHARED_FLAGS)
CXXFLAGS=-std=c++17 -Wall -O2 -g $(SHARED_FLAGS)
LDFLAGS=-lm
