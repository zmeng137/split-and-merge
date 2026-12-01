# Developer-only target, included after Makefile and config/lingsheng.mk.
# Same strict native toolchain/library profile as native-sector-completion.mk.
NATIVE_OPT_COMPAT_SOURCES := \
  tools/sam_zn_validation/optimization_compatibility_main.cc \
  tools/sam_zn_validation/optimization_compatibility_support.cc \
  tools/sam_zn_validation/optimization_compatibility_gemm.cc \
  tools/sam_zn_validation/optimization_compatibility_center.cc \
  tools/sam_zn_validation/optimization_compatibility_svd.cc \
  tools/sam_zn_validation/optimization_compatibility_orientation.cc \
  tools/sam_zn_center_bench/suite.cc tools/sam_zn_center_bench/fixture.cc \
  sam_lingsheng/thread_policy.cc sam/local/memory_budget.cc \
  sam/platform/scalapack_block_cyclic_layout.cc \
  sam/platform/scalapack_native_gemm.cc sam/platform/scalapack_native_tensor.cc \
  sam/platform/scalapack_native_factorization.cc sam/platform/scalapack_zn_tensor.cc \
  sam/platform/scalapack_zn_columns.cc sam/platform/scalapack_zn_factorization.cc \
  sam/platform/scalapack_zn_partial_factorization.cc sam/platform/zn_svd_row_cache.cc \
  sam/symmetry/zn_tensor_layout.cc sam/symmetry/zn_column_basis.cc
NATIVE_OPT_COMPAT_BUILD ?= $(SAM_LINGSHENG_BUILD_DIR)/optimization-compatibility-objects
NATIVE_OPT_COMPAT_OBJECTS := $(patsubst %.cc,$(NATIVE_OPT_COMPAT_BUILD)/%.o,$(NATIVE_OPT_COMPAT_SOURCES))
NATIVE_OPT_COMPAT_OUTPUT := $(SAM_LINGSHENG_BUILD_DIR)/sam-native-optimization-compatibility.out
NATIVE_OPT_COMPAT_RECIPE := $(lastword $(MAKEFILE_LIST))

.PHONY: native-optimization-compatibility native-optimization-compatibility-object-closure
native-optimization-compatibility: $(NATIVE_OPT_COMPAT_OUTPUT)
native-optimization-compatibility-object-closure:
	@printf '%s\n' $(NATIVE_OPT_COMPAT_OBJECTS)

$(NATIVE_OPT_COMPAT_OBJECTS): $(NATIVE_OPT_COMPAT_BUILD)/%.o: %.cc $(SAM_LINGSHENG_BUILD_DIR)/context $(NATIVE_OPT_COMPAT_RECIPE) | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) -UNDEBUG -ffunction-sections -fdata-sections -MMD -MP -MF $(@:.o=.d).new -MT $@ -c $< -o $@.new
	@mv $(@:.o=.d).new $(@:.o=.d)
	@mv $@.new $@

$(NATIVE_OPT_COMPAT_OUTPUT): $(NATIVE_OPT_COMPAT_OBJECTS) $(SAM_LINGSHENG_BUILD_DIR)/link-context $(NATIVE_OPT_COMPAT_RECIPE)
	$(SAM_STAGE2B4A_MPICXX) $(filter %.o,$^) -o $@.new $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -Wl,--gc-sections,--no-as-needed -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
	@mv $@.new $@

-include $(NATIVE_OPT_COMPAT_OBJECTS:.o=.d)
