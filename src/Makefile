# Production build entrypoints. Historical development targets live in Git history.
.DEFAULT_GOAL := sam-lingsheng
OPENMP_FLAGS ?= -fopenmp
SAM_STAGE2B4A_MPICXX ?= mpicxx
SAM_STAGE2B4B_MPICXX ?= mpicxx
SAM_STAGE2B4B_MPIEXEC ?= mpiexec
SAM_STAGE2B4B_MPI_TIMEOUT ?= 120s
SAM_STAGE2B4B_SCALAPACK_CPPFLAGS ?=
SAM_STAGE2B4B_SCALAPACK_LIBS ?= -lscalapack-openmpi
SAM_GENERIC_MPI_PRODUCT_LDLIBS ?= $(SAM_STAGE2B4B_SCALAPACK_LIBS) -llapack -lblas
SAM_PRODUCT_LOCAL_MATH_CPPFLAGS ?= -DSAM_LOCAL_MATH_BACKEND_SYSTEM=1
SAM_PRODUCT_LOCAL_MATH_LDLIBS ?=

include mk/product_sources.mk
include mk/sam_lingsheng.mk

# Pure host planning utility; no MPI/BLAS link and no job submission.
ZN_RESOURCE_CXX ?= c++
ZN_RESOURCE_BUILD ?= ../build/zn-resource
.PHONY: zn-resource-plan
zn-resource-plan: $(ZN_RESOURCE_BUILD)/zn-resource-plan
$(ZN_RESOURCE_BUILD)/zn-resource-plan: apps/zn_resource_plan/main.cc sam/core/strict_json.cc $(wildcard sam/planning/zn_resource*.h) sam/symmetry/zn_partial_effort.h sam/symmetry/distributed/sector_parallel/sector_grid_plan.h sam/symmetry/distributed/sector_parallel/sector_group_plan.h
	@mkdir -p $(ZN_RESOURCE_BUILD)
	$(ZN_RESOURCE_CXX) -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off -Isam -isystem third_party apps/zn_resource_plan/main.cc sam/core/strict_json.cc -o $@
