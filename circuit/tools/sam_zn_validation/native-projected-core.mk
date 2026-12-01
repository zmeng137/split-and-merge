# Developer control. Use the existing strict MPI product recipe and libraries.
include tools/sam_zn_validation/native-optimization-compatibility.mk
NATIVE_PROJECTED_CORE_TEST := $(NATIVE_OPT_COMPAT_BUILD)/tools/sam_zn_validation/projected_core_native_test.o
NATIVE_PROJECTED_CORE_OBJECTS := $(addprefix $(NATIVE_OPT_COMPAT_BUILD)/, \
  sam/local/memory_budget.o sam/platform/scalapack_block_cyclic_layout.o \
  sam/platform/scalapack_native_gemm.o sam/platform/scalapack_native_factorization.o) $(NATIVE_PROJECTED_CORE_TEST)
NATIVE_PROJECTED_CORE_OUTPUT := $(SAM_LINGSHENG_BUILD_DIR)/sam-native-projected-core.out

.PHONY: native-projected-core
native-projected-core: $(NATIVE_PROJECTED_CORE_OUTPUT)

$(NATIVE_PROJECTED_CORE_TEST): tools/sam_zn_validation/projected_core_native_test.cc $(SAM_LINGSHENG_BUILD_DIR)/context tools/sam_zn_validation/native-projected-core.mk | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) -UNDEBUG -ffunction-sections -fdata-sections -MMD -MP -MF $(@:.o=.d).new -MT $@ -c $< -o $@.new
	@mv $(@:.o=.d).new $(@:.o=.d)
	@mv $@.new $@

$(NATIVE_PROJECTED_CORE_OUTPUT): $(NATIVE_PROJECTED_CORE_OBJECTS) $(SAM_LINGSHENG_BUILD_DIR)/link-context
	$(SAM_STAGE2B4A_MPICXX) $(filter %.o,$^) -o $@.new $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -Wl,--gc-sections,--no-as-needed -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
	@mv $@.new $@

-include $(NATIVE_PROJECTED_CORE_TEST:.o=.d)
