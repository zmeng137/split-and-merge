# Standalone build; no production target or binary is changed.
MPICXX ?= mpicxx
BUILD ?= ../build/measure/objects
EXE ?= ../build/measure/sam-measure-bench.out
SCALAPACK_LIBS ?= -lscalapack-openmpi -lopenblas
BACKEND_FLAGS ?= -DSAM_LOCAL_MATH_BACKEND_SYSTEM=1
SOURCES := sam/profiling/exclusive_interval_ledger.cc sam/profiling/performance_profile.cc \
 sam/core/sha256.cc sam/linalg/memory_budget.cc sam/mps/local/truncation_policy.cc \
 sam/parallel/collective_transport.cc sam/parallel/tensor_shard.cc \
 sam/mps/distributed_block_mps.cc sam/mps/distributed_publication_types.cc \
 sam/io/canonical_distributed_checkpoint.cc sam/io/distributed_checkpoint.cc \
 sam/io/canonical_distributed_checkpoint_v2.cc sam/io/distributed_checkpoint_v2.cc \
 sam/io/native_checkpoint_payload.cc sam/io/native_checkpoint_v1.cc sam/io/native_checkpoint_v1_recovery.cc \
 sam/mps/distributed_runner_contracts.cc sam/mps/physical_axis_recovery_placement.cc \
 sam/parallel/process_group_placement.cc sam/runtime/resource_inventory.cc \
 sam/parallel/mpi_collective_transport.cc sam/io/mpi_distributed_checkpoint_io.cc \
 sam/runtime/generic_mpi_hardware_identity.cc sam/profiling/generic_mpi_runtime_profile.cc \
 sam/measurement/distributed_transfer.cc sam/measurement/born_sampling.cc \
 sam/measurement/connected_correlators.cc \
 sam/measurement/sampling_execution_plan.cc sam/measurement/mpi_measurement_backend.cc \
 sam/parallel/scalapack_native_gemm.cc sam/parallel/scalapack_native_tensor.cc \
 sam/parallel/scalapack_block_cyclic_layout.cc platforms/lingsheng/thread_policy.cc platforms/lingsheng/runtime_matrix_tile.cc \
 apps/measure/benchmark.cc
OBJECTS := $(addprefix $(BUILD)/,$(SOURCES:.cc=.o))
FLAGS = -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fopenmp -pthread -I. -Isam -Ithird_party -Wall -Wextra -Wpedantic -Werror \
 -ffunction-sections -fdata-sections -DOMPI_SKIP_MPICXX -DSAM_CHECKPOINT_OPENSSL=1 $(BACKEND_FLAGS)
.PHONY: all
all: $(EXE)
$(EXE): $(OBJECTS)
	@mkdir -p $(dir $@)
	$(MPICXX) $(OBJECTS) -fopenmp -pthread -Wl,--gc-sections -ldl $(SCALAPACK_LIBS) -o $@
$(BUILD)/%.o: %.cc mk/measure.mk
	@mkdir -p $(dir $@)
	$(MPICXX) $(FLAGS) -MMD -MP -c $< -o $@
-include $(OBJECTS:.o=.d)
