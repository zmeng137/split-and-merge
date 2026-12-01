# Separate product entry; inclusion does not change existing SAM targets.
SAM_LINGSHENG_EXE ?= sam.out
SAM_LINGSHENG_BUILD_DIR ?= tmp/sam-lingsheng-product
SAM_LINGSHENG_LINK_FLAGS ?=
SAM_LINGSHENG_OPT_LEVEL ?= 2
ifeq ($(filter $(SAM_LINGSHENG_OPT_LEVEL),0 1 2 3),)
$(error SAM_LINGSHENG_OPT_LEVEL must be 0, 1, 2 or 3)
endif
SAM_LINGSHENG_SOURCE_COMMIT ?= $(shell git -c safe.directory="$(CURDIR)" rev-parse --verify HEAD 2>/dev/null)
SAM_LINGSHENG_EXTRA_SOURCES := $(filter-out sam_lingsheng/factor%.cc,$(wildcard sam_lingsheng/*.cc)) sam/benchmark/lingsheng_benchmark_inputs.cc
SAM_LINGSHENG_NATIVE_SOURCES := sam/platform/mpi_native_contained_layer.cc \
  sam/platform/scalapack_native_tensor.cc sam/platform/scalapack_native_factorization.cc \
  sam/platform/scalapack_native_gemm.cc sam/platform/scalapack_native_mps.cc \
  sam/platform/mpi_native_resident_flow.cc sam/platform/mpi_native_tensor_runtime.cc \
  sam/app/sam_product_stage.cc sam/app/sam_swap_product_service.cc sam/distributed/swap_program.cc sam/distributed/auto_route.cc \
  sam/platform/mpi_swap_mps_runtime.cc sam/platform/mpi_swap_moments.cc \
  sam/symmetry/zn_column_basis.cc sam/symmetry/zn_tensor_layout.cc sam/symmetry/zn_swap_plan.cc \
  sam/platform/scalapack_zn_factorization.cc sam/platform/scalapack_zn_moments.cc \
  sam/platform/scalapack_zn_partial_factorization.cc sam/platform/zn_svd_row_cache.cc \
  sam/platform/scalapack_zn_tensor.cc sam/platform/scalapack_zn_gates.cc \
  sam/platform/scalapack_zn_columns.cc sam/platform/scalapack_zn_grouped_gates.cc \
  sam/platform/scalapack_zn_swap_runtime.cc sam/platform/scalapack_zn_state_io.cc benchmark/zn_matched_resume.cc \
  sam/platform/mpi_measurement_backend.cc \
  sam/distributed/distributed_native_state_transaction.cc sam/distributed/native_resident_flow.cc
SAM_LINGSHENG_PRODUCT_SOURCES = $(sort $(SAM_JOB_PRODUCTION_SOURCES) $(SAM_LINGSHENG_EXTRA_SOURCES) $(SAM_LINGSHENG_NATIVE_SOURCES))
SAM_LINGSHENG_PRODUCT_OBJECTS = $(patsubst %.cc,$(SAM_LINGSHENG_BUILD_DIR)/%.o,$(SAM_LINGSHENG_PRODUCT_SOURCES))
SAM_LINGSHENG_PRODUCT_FLAGS = -std=c++17 -O$(SAM_LINGSHENG_OPT_LEVEL) -fno-fast-math -ffp-contract=off -I. -Isam -Ithird_party \
  $(SAM_PRODUCT_LOCAL_MATH_CPPFLAGS) $(SAM_STAGE2B4B_SCALAPACK_CPPFLAGS) \
  -DSAM_JOB_ENTRY_NO_MAIN=1 -DSAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION=1 -DSAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS=1 -DSAM_CHECKPOINT_OPENSSL=1 -DSAM_MEASUREMENT_SCALAPACK_ENABLED=1 \
  -Wall -Wextra -Wpedantic -Werror $(OPENMP_FLAGS)

.PHONY: sam-lingsheng sam-lingsheng-build-context sam-lingsheng-force-context
# Content stamps keep cached objects when flags and source identity are stable.
sam-lingsheng-force-context:
sam-lingsheng-build-context:
	@if test -n '$(SAM_LINGSHENG_COMPILER)'; then $(MAKE) -f Makefile -f config/lingsheng.mk sam-lingsheng-verify-installed; fi
$(SAM_LINGSHENG_BUILD_DIR)/context: sam-lingsheng-force-context
	@mkdir -p $(SAM_LINGSHENG_BUILD_DIR)
	@printf '%s\n' '$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(SAM_LINGSHENG_BUILD_DIR)/link-context: sam-lingsheng-force-context
	@mkdir -p $(SAM_LINGSHENG_BUILD_DIR)
	@printf '%s\n' '$(SAM_STAGE2B4A_MPICXX) $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(SAM_LINGSHENG_BUILD_DIR)/source: sam-lingsheng-force-context
	@mkdir -p $(SAM_LINGSHENG_BUILD_DIR)
	@python3 -c 'import re,sys; v=sys.argv[1]; sys.exit(0 if re.fullmatch("[0-9a-f]{40}",v) and v!="0"*40 else "invalid source commit")' '$(SAM_LINGSHENG_SOURCE_COMMIT)'
	@printf '%s\n' '$(SAM_LINGSHENG_SOURCE_COMMIT)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(SAM_LINGSHENG_BUILD_DIR)/sam/app/sam_product_mpi_main.o $(SAM_LINGSHENG_BUILD_DIR)/sam_lingsheng/main.o: $(SAM_LINGSHENG_BUILD_DIR)/source
$(SAM_LINGSHENG_BUILD_DIR)/%.o: %.cc $(SAM_LINGSHENG_BUILD_DIR)/context | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) -DSAM_SOURCE_COMMIT=\"$(SAM_LINGSHENG_SOURCE_COMMIT)\" -MMD -MP -c $< -o $@
$(SAM_LINGSHENG_EXE): $(SAM_LINGSHENG_PRODUCT_OBJECTS) $(SAM_LINGSHENG_BUILD_DIR)/link-context
	$(SAM_STAGE2B4A_MPICXX) $(filter %.o,$^) -o $@ $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
sam-lingsheng: $(SAM_LINGSHENG_EXE)
-include $(SAM_LINGSHENG_PRODUCT_OBJECTS:.o=.d)
