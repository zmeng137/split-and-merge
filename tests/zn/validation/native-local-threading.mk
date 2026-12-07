# Assemble this fragment and its source in ../tests/zn/validation.
# Load after Makefile and the site's config/lingsheng.mk.
NATIVE_LOCAL_THREADING_SOURCES := \
  ../tests/zn/validation/native_local_threading_test.cc \
  platforms/lingsheng/thread_policy.cc sam/linalg/memory_budget.cc \
  sam/parallel/scalapack_native_gemm.cc sam/parallel/scalapack_native_tensor.cc \
  sam/symmetry/distributed/scalapack_zn_tensor.cc sam/symmetry/distributed/scalapack_zn_columns.cc \
  sam/symmetry/zn_tensor_layout.cc sam/symmetry/zn_column_basis.cc
NATIVE_LOCAL_THREADING_BUILD := $(SAM_LINGSHENG_BUILD_DIR)/local-threading-objects
NATIVE_LOCAL_THREADING_OBJECTS := $(patsubst %.cc,$(NATIVE_LOCAL_THREADING_BUILD)/%.o,$(NATIVE_LOCAL_THREADING_SOURCES))
NATIVE_LOCAL_THREADING_OUTPUT := $(SAM_LINGSHENG_BUILD_DIR)/sam-native-local-threading.out
NATIVE_LOCAL_THREADING_RECIPE := $(lastword $(MAKEFILE_LIST))

.PHONY: native-local-threading native-local-threading-object-closure
native-local-threading: $(NATIVE_LOCAL_THREADING_OUTPUT)
native-local-threading-object-closure:
	@printf '%s\n' $(NATIVE_LOCAL_THREADING_OBJECTS)

$(NATIVE_LOCAL_THREADING_OBJECTS): $(NATIVE_LOCAL_THREADING_BUILD)/%.o: %.cc $(SAM_LINGSHENG_BUILD_DIR)/context $(NATIVE_LOCAL_THREADING_RECIPE) | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) -UNDEBUG -ffunction-sections -fdata-sections -MMD -MP -MF $(@:.o=.d).new -MT $@ -c $< -o $@.new
	@mv $(@:.o=.d).new $(@:.o=.d)
	@mv $@.new $@

$(NATIVE_LOCAL_THREADING_OUTPUT): $(NATIVE_LOCAL_THREADING_OBJECTS) $(SAM_LINGSHENG_BUILD_DIR)/link-context $(NATIVE_LOCAL_THREADING_RECIPE)
	$(SAM_STAGE2B4A_MPICXX) $(filter %.o,$^) -o $@.new $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -Wl,--gc-sections,--no-as-needed -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
	@mv $@.new $@

-include $(NATIVE_LOCAL_THREADING_OBJECTS:.o=.d)
