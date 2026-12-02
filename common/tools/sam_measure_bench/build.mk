# Standalone build; no production target or binary is changed.
MPICXX ?= mpicxx
BUILD ?= .measurement-bench-build
EXE ?= $(BUILD)/sam-measure-bench.out
SCALAPACK_LIBS ?= -lscalapack-openmpi -lopenblas
BACKEND_FLAGS ?= -DSAM_LOCAL_MATH_BACKEND_SYSTEM=1
SOURCES := sam/benchmark/exclusive_interval_ledger.cc sam/benchmark/performance_profile.cc \
 sam/contracts/sha256.cc sam/local/memory_budget.cc sam/local/truncation_policy.cc \
 sam/distributed/collective_transport.cc sam/distributed/tensor_shard.cc \
 sam/distributed/distributed_block_mps.cc sam/distributed/distributed_publication_types.cc \
 sam/distributed/canonical_distributed_checkpoint.cc sam/distributed/distributed_checkpoint.cc \
 sam/distributed/canonical_distributed_checkpoint_v2.cc sam/distributed/distributed_checkpoint_v2.cc \
 sam/distributed/native_checkpoint_payload.cc sam/distributed/native_checkpoint_v1.cc sam/distributed/native_checkpoint_v1_recovery.cc \
 sam/distributed/distributed_runner_contracts.cc sam/distributed/physical_axis_recovery_placement.cc \
 sam/distributed/process_group_placement.cc sam/resource/resource_inventory.cc \
 sam/platform/mpi_collective_transport.cc sam/platform/mpi_distributed_checkpoint_io.cc \
 sam/platform/generic_mpi_hardware_identity.cc sam/platform/generic_mpi_runtime_profile.cc \
 sam/measurement/distributed_transfer.cc sam/measurement/born_sampling.cc \
 sam/measurement/connected_correlators.cc \
 sam/measurement/sampling_execution_plan.cc sam/platform/mpi_measurement_backend.cc \
 sam/platform/scalapack_native_gemm.cc sam/platform/scalapack_native_tensor.cc \
 sam/platform/scalapack_block_cyclic_layout.cc sam_lingsheng/thread_policy.cc sam_lingsheng/runtime_matrix_tile.cc \
 tools/sam_measure_bench/benchmark.cc
OBJECTS := $(addprefix $(BUILD)/,$(SOURCES:.cc=.o))
FLAGS = -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fopenmp -pthread -I. -Isam -Ithird_party -Wall -Wextra -Wpedantic -Werror \
 -ffunction-sections -fdata-sections -DOMPI_SKIP_MPICXX -DSAM_CHECKPOINT_OPENSSL=1 $(BACKEND_FLAGS)
.PHONY: all
all: $(EXE)
$(EXE): $(OBJECTS)
	@mkdir -p $(dir $@)
	$(MPICXX) $(OBJECTS) -fopenmp -pthread -Wl,--gc-sections -ldl $(SCALAPACK_LIBS) -o $@
$(BUILD)/%.o: %.cc tools/sam_measure_bench/build.mk
	@mkdir -p $(dir $@)
	$(MPICXX) $(FLAGS) -MMD -MP -c $< -o $@
-include $(OBJECTS:.o=.d)
