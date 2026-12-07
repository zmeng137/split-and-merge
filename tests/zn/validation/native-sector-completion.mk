# Include after Makefile and config/lingsheng.mk in the assembled source tree.
NATIVE_SECTOR_COMPLETION_SOURCES := \
  ../tests/zn/validation/native_sector_completion_test.cc \
  platforms/lingsheng/thread_policy.cc sam/linalg/memory_budget.cc \
  sam/parallel/scalapack_block_cyclic_layout.cc \
  sam/parallel/scalapack_native_gemm.cc sam/parallel/scalapack_native_tensor.cc \
  sam/parallel/scalapack_native_factorization.cc sam/symmetry/distributed/scalapack_zn_tensor.cc \
  sam/symmetry/distributed/scalapack_zn_columns.cc sam/symmetry/distributed/scalapack_zn_factorization.cc \
  sam/symmetry/distributed/scalapack_zn_partial_factorization.cc sam/symmetry/distributed/zn_svd_row_cache.cc \
  sam/symmetry/zn_tensor_layout.cc sam/symmetry/zn_column_basis.cc
NATIVE_SECTOR_COMPLETION_BUILD ?= $(SAM_LINGSHENG_BUILD_DIR)/sector-completion-objects
NATIVE_SECTOR_COMPLETION_OBJECTS := $(patsubst %.cc,$(NATIVE_SECTOR_COMPLETION_BUILD)/%.o,$(NATIVE_SECTOR_COMPLETION_SOURCES))
NATIVE_SECTOR_COMPLETION_OUTPUT := $(SAM_LINGSHENG_BUILD_DIR)/sam-native-sector-completion.out
NATIVE_SECTOR_COMPLETION_RECIPE := $(lastword $(MAKEFILE_LIST))

.PHONY: native-sector-completion native-sector-completion-object-closure
native-sector-completion: $(NATIVE_SECTOR_COMPLETION_OUTPUT)
native-sector-completion-object-closure:
	@printf '%s\n' $(NATIVE_SECTOR_COMPLETION_OBJECTS)

# The campaign may stage hash-compatible objects and matching .d files here.
# The compiler-emitted prerequisites cover indirect headers, including those
# used by unchanged translation units such as scalapack_zn_tensor.cc.
$(NATIVE_SECTOR_COMPLETION_OBJECTS): $(NATIVE_SECTOR_COMPLETION_BUILD)/%.o: %.cc $(SAM_LINGSHENG_BUILD_DIR)/context $(NATIVE_SECTOR_COMPLETION_RECIPE) | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) -UNDEBUG -ffunction-sections -fdata-sections -MMD -MP -MF $(@:.o=.d).new -MT $@ -c $< -o $@.new
	@mv $(@:.o=.d).new $(@:.o=.d)
	@mv $@.new $@

$(NATIVE_SECTOR_COMPLETION_OUTPUT): $(NATIVE_SECTOR_COMPLETION_OBJECTS) $(SAM_LINGSHENG_BUILD_DIR)/link-context $(NATIVE_SECTOR_COMPLETION_RECIPE)
	$(SAM_STAGE2B4A_MPICXX) $(filter %.o,$^) -o $@.new $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -Wl,--gc-sections,--no-as-needed -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
	@mv $@.new $@

-include $(NATIVE_SECTOR_COMPLETION_OBJECTS:.o=.d)
