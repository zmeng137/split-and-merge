# Developer-only extension. Keep the previously verified object recipes and
# directory intact so the target can reuse their dependency-tracked objects.
include ../tests/zn/validation/native-optimization-compatibility.mk

NATIVE_HANDOFF_EXTRA_SOURCES := \
  ../tests/zn/validation/layout_handoff_main.cc \
  ../tests/zn/validation/layout_handoff_columns.cc \
  ../tests/zn/validation/layout_handoff_runtime.cc \
  sam/mps/swap/swap_program.cc sam/mps/swap/auto_route.cc \
  sam/symmetry/zn_swap_plan.cc sam/symmetry/distributed/scalapack_zn_swap_runtime.cc \
  sam/symmetry/distributed/scalapack_zn_gates.cc sam/symmetry/distributed/scalapack_zn_grouped_gates.cc \
  sam/symmetry/distributed/scalapack_zn_moments.cc sam/symmetry/distributed/scalapack_zn_state_io.cc \
  sam/core/sha256.cc sam/io/native_checkpoint_payload.cc
NATIVE_HANDOFF_EXTRA_OBJECTS := $(patsubst %.cc,$(NATIVE_OPT_COMPAT_BUILD)/%.o,$(NATIVE_HANDOFF_EXTRA_SOURCES))
NATIVE_HANDOFF_OBJECTS := $(filter-out $(NATIVE_OPT_COMPAT_BUILD)/../tests/zn/center/% \
  $(NATIVE_OPT_COMPAT_BUILD)/../tests/zn/validation/optimization_compatibility_main.o \
  $(NATIVE_OPT_COMPAT_BUILD)/../tests/zn/validation/optimization_compatibility_center.o \
  $(NATIVE_OPT_COMPAT_BUILD)/../tests/zn/validation/optimization_compatibility_gemm.o \
  $(NATIVE_OPT_COMPAT_BUILD)/../tests/zn/validation/optimization_compatibility_svd.o, \
  $(NATIVE_OPT_COMPAT_OBJECTS)) $(NATIVE_HANDOFF_EXTRA_OBJECTS)
NATIVE_HANDOFF_OUTPUT := $(SAM_LINGSHENG_BUILD_DIR)/sam-native-layout-handoff.out
NATIVE_HANDOFF_RECIPE := $(lastword $(MAKEFILE_LIST))

.PHONY: native-layout-handoff native-layout-handoff-object-closure
native-layout-handoff: $(NATIVE_HANDOFF_OUTPUT)
native-layout-handoff-object-closure:
	@printf '%s\n' $(NATIVE_OPT_COMPAT_OBJECTS) $(NATIVE_HANDOFF_EXTRA_OBJECTS)

$(NATIVE_HANDOFF_EXTRA_OBJECTS): $(NATIVE_OPT_COMPAT_BUILD)/%.o: %.cc $(SAM_LINGSHENG_BUILD_DIR)/context $(NATIVE_HANDOFF_RECIPE) | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_PRODUCT_FLAGS) -UNDEBUG -ffunction-sections -fdata-sections -MMD -MP -MF $(@:.o=.d).new -MT $@ -c $< -o $@.new
	@mv $(@:.o=.d).new $(@:.o=.d)
	@mv $@.new $@

$(NATIVE_HANDOFF_OUTPUT): $(NATIVE_HANDOFF_OBJECTS) $(SAM_LINGSHENG_BUILD_DIR)/link-context $(NATIVE_HANDOFF_RECIPE)
	$(SAM_STAGE2B4A_MPICXX) $(filter %.o,$^) -o $@.new $(OPENMP_FLAGS) $(SAM_LINGSHENG_LINK_FLAGS) -Wl,--gc-sections,--no-as-needed -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
	@mv $@.new $@

-include $(NATIVE_HANDOFF_EXTRA_OBJECTS:.o=.d)
