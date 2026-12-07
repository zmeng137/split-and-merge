SAM_X86_FLAGS = -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fopenmp \
 -I. -Isam -Ithird_party -Wall -Wextra -Wpedantic -Werror -DOMPI_SKIP_MPICXX=1 \
 -DSAM_LOCAL_MATH_BACKEND_SYSTEM=1 -DSAM_JOB_ENTRY_NO_MAIN=1 \
 -DSAM_CHECKPOINT_OPENSSL=1 -DSAM_MEASUREMENT_SCALAPACK_ENABLED=1 \
 -DSAM_PRODUCT_FIXED_WORKER_LIMIT=1
SAM_X86_SOURCES = $(sort $(SAM_JOB_PRODUCTION_SOURCES) \
 $(filter-out platforms/lingsheng/main.cc,$(SAM_LINGSHENG_EXTRA_SOURCES)) \
 $(SAM_LINGSHENG_NATIVE_SOURCES) \
 platforms/x86/main.cc platforms/x86/run_cli.cc platforms/x86/plan.cc platforms/x86/parallel_memory.cc \
 platforms/x86/swap_adapter.cc platforms/x86/circuit_adapter.cc)
SAM_X86_OBJECTS = $(patsubst %.cc,$(SAM_X86_BUILD_DIR)/%.o,$(SAM_X86_SOURCES))
.PHONY: sam-x86 sam-x86-force
sam-x86-force:
$(SAM_X86_BUILD_DIR)/context: sam-x86-force
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(SAM_X86_MPICXX) $(SAM_X86_FLAGS) $(SAM_X86_SOURCE_COMMIT)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(SAM_X86_BUILD_DIR)/link-context: sam-x86-force
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(SAM_X86_MPICXX) -fopenmp $(SAM_X86_LIBS)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(SAM_X86_BUILD_DIR)/%.o: %.cc $(SAM_X86_BUILD_DIR)/context
	@mkdir -p $(dir $@)
	$(SAM_X86_MPICXX) $(SAM_X86_FLAGS) -DSAM_SOURCE_COMMIT=\"$(SAM_X86_SOURCE_COMMIT)\" -MMD -MP -c $< -o $@
$(SAM_X86_EXE): $(SAM_X86_OBJECTS) $(SAM_X86_BUILD_DIR)/link-context
	$(SAM_X86_MPICXX) $(filter %.o,$^) -fopenmp $(SAM_X86_LIBS) -o $@
sam-x86: $(SAM_X86_EXE)
-include $(SAM_X86_OBJECTS:.o=.d)

# Separate explicit setup executable; shares ordinary numerical objects.
SAM_X86_QUALIFY_EXE ?= ../build/x86/sam-qualify.out
SAM_X86_QUALIFY_SOURCES = platforms/x86/qualification/main.cc platforms/x86/qualification/reference_distributed_occurrence_dense.cc
SAM_X86_QUALIFY_OBJECTS = $(patsubst %.cc,$(SAM_X86_BUILD_DIR)/%.o,$(SAM_X86_QUALIFY_SOURCES))
$(SAM_X86_QUALIFY_EXE): $(filter-out $(SAM_X86_BUILD_DIR)/platforms/x86/main.o,$(SAM_X86_OBJECTS)) $(SAM_X86_QUALIFY_OBJECTS) $(SAM_X86_BUILD_DIR)/link-context
	$(SAM_X86_MPICXX) $(filter %.o,$^) -fopenmp $(SAM_X86_LIBS) -o $@
.PHONY: sam-x86-qualify
sam-x86-qualify: $(SAM_X86_QUALIFY_EXE)
-include $(SAM_X86_QUALIFY_OBJECTS:.o=.d)
