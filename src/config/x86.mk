# Explicit Open MPI / OpenBLAS / Netlib ScaLAPACK LP64 profile.
# make -f Makefile -f config/x86.mk sam-x86
SAM_X86_MPICXX ?= mpicxx
SAM_X86_SCALAPACK_LIBS ?= -lscalapack-openmpi
SAM_X86_LIBS ?= $(SAM_X86_SCALAPACK_LIBS) -lopenblas -ldl
SAM_X86_BUILD_DIR ?= ../build/x86/objects
SAM_X86_EXE ?= ../build/x86/sam.out
SAM_X86_SOURCE_COMMIT ?= $(shell git rev-parse HEAD)
include mk/sam_x86.mk
