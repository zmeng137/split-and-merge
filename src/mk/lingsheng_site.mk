# Runtime context binding reuses the product objects and compiler/provider identity.
# Fixed numerical qualification is an explicit local-test target.
SAM_LINGSHENG_VALIDATION_DIR ?= ../build/product/validation-objects
SAM_LINGSHENG_CONTEXT_EXE ?= ../build/product/sam-context.out
SAM_LINGSHENG_VALIDATION_FLAGS = $(SAM_LINGSHENG_PRODUCT_FLAGS)
SAM_LINGSHENG_VALIDATION_CONTEXT_SOURCES = $(sort \
  $(filter-out platforms/lingsheng/main.cc,$(SAM_LINGSHENG_PRODUCT_SOURCES)) \
  sam/runtime/shared_filesystem_qualification.cc \
  platforms/lingsheng/validation/context_main.cc)
SAM_LINGSHENG_VALIDATION_CONTEXT_OBJECTS = \
  $(patsubst %.cc,$(SAM_LINGSHENG_BUILD_DIR)/%.o,$(filter-out platforms/lingsheng/main.cc,$(SAM_LINGSHENG_PRODUCT_SOURCES))) \
  $(SAM_LINGSHENG_VALIDATION_DIR)/sam/runtime/shared_filesystem_qualification.o \
  $(SAM_LINGSHENG_VALIDATION_DIR)/platforms/lingsheng/validation/context_main.o
.PHONY: sam-lingsheng-validation-site sam-lingsheng-validation-binaries
$(SAM_LINGSHENG_VALIDATION_DIR)/context: sam-lingsheng-force-context
	@mkdir -p $(SAM_LINGSHENG_VALIDATION_DIR)
	@printf '%s\n' '$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_VALIDATION_FLAGS) $(SAM_LINGSHENG_SOURCE_COMMIT)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(SAM_LINGSHENG_VALIDATION_DIR)/%.o: %.cc $(SAM_LINGSHENG_VALIDATION_DIR)/context $(SAM_LINGSHENG_BUILD_DIR)/source | sam-lingsheng-build-context
	@mkdir -p $(dir $@)
	$(SAM_STAGE2B4A_MPICXX) $(SAM_LINGSHENG_VALIDATION_FLAGS) -DSAM_SOURCE_COMMIT=\"$(SAM_LINGSHENG_SOURCE_COMMIT)\" -MMD -MP -c $< -o $@
$(SAM_LINGSHENG_CONTEXT_EXE): $(SAM_LINGSHENG_VALIDATION_CONTEXT_OBJECTS)
	$(SAM_STAGE2B4A_MPICXX) $^ -o $@ $(OPENMP_FLAGS) -ldl $(SAM_PRODUCT_LOCAL_MATH_LDLIBS) $(SAM_GENERIC_MPI_PRODUCT_LDLIBS)
sam-lingsheng-validation-site: $(SAM_LINGSHENG_CONTEXT_EXE)
sam-lingsheng-validation-binaries: sam-lingsheng-validation-site
-include $(SAM_LINGSHENG_VALIDATION_CONTEXT_OBJECTS:.o=.d)

# Explicit local numerical qualification remains available only with test sources.
