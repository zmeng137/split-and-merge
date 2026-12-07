// Explicit installation qualification. Never linked into sam.out.
#include "platforms/x86/qualification/occurrence_fixture.inc"
#include "core/sha256.h"
#include "json.hpp"
#include <filesystem>
#include <omp.h>
extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();
namespace {
void Publish(const std::string& path, const std::string& bytes) {
  std::ofstream out(path + ".tmp", std::ios::binary | std::ios::trunc);
  out << bytes;
  out.close();
  if (!out || std::rename((path + ".tmp").c_str(), path.c_str()) != 0)
    throw std::runtime_error("cannot publish qualification output");
}
}
int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
    return 2;
  int rank = 0, size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int failed = 0;
  try {
    CheckState checks;
    PrepareQualificationFixture(MPI_COMM_WORLD, "installation-startup", [&] {
    if (provided < MPI_THREAD_FUNNELED || size != 8 || argc != 5 ||
        std::string(argv[1]) != "--proof" || std::string(argv[3]) != "--manifest")
      throw std::invalid_argument("requires eight ranks: --proof FILE --manifest FILE");
    omp_set_dynamic(0); omp_set_num_threads(1); openblas_set_num_threads(1);
    if (omp_get_max_threads() != 1 || openblas_get_num_threads() != 1)
      throw std::runtime_error("qualification cannot enforce T1");
    checks.world_rank = rank;
    checks.scenario = "x86-install-qualification";
    });
    const auto ranks = static_cast<std::size_t>(size);
    std::optional<QualificationFixture> fixture_storage;
    std::unique_ptr<ResourceInventory> inventory_storage;
    std::unique_ptr<ExclusiveRankQuota> quota_storage;
    std::unique_ptr<ResourceEnvelope> resources_storage;
    std::unique_ptr<ProcessGroupPlacement> placement_storage;
    PrepareQualificationFixture(MPI_COMM_WORLD, "installation-fixture", [&] {
      CheckBlockCyclicOracle(ranks, HostileMutation::kNone, &checks);
      fixture_storage.emplace(BuildQualificationFixture(ranks));
      inventory_storage.reset(new ResourceInventory(MakeInventory(ranks)));
      quota_storage.reset(new ExclusiveRankQuota(MakeQuota(*inventory_storage, ranks)));
      resources_storage.reset(new ResourceEnvelope(ResolveResourceEnvelope(*inventory_storage, *quota_storage, ResourceCaps{})));
      placement_storage.reset(new ProcessGroupPlacement(BuildProcessGroupPlacement(*inventory_storage, *quota_storage,
          {kGroupId, NonidentityWorldOrder(ranks)})));
    });
    const auto& fixture = *fixture_storage;
    const auto& inventory = *inventory_storage;
    const auto& quota = *quota_storage;
    const auto& resources = *resources_storage;
    const auto& placement = *placement_storage;
    auto transport = sam::platform::BuildMpiCollectiveTransport(MPI_COMM_WORLD, placement, 1U << 20U);
    auto backends = BuildQualificationCandidateFactory(*transport);
    std::optional<sam::CircuitIR> circuit_storage;
    std::optional<sam::local::CrossBlockGateTask> task_storage;
    nlohmann::ordered_json proof;
    PrepareQualificationFixture(MPI_COMM_WORLD, "installation-proof", [&] {
    circuit_storage.emplace(MakeCircuit());
    task_storage.emplace(MakeTask(*circuit_storage, fixture));
    proof = nlohmann::ordered_json{{"schema", "sam.x86-qualification-proof.v1"},
      {"rank_count", size}, {"grid", {2, 4}}, {"threads", 1},
      {"compiler", __VERSION__}, {"source_commit", SAM_SOURCE_COMMIT},
      {"qualifier_sha256", sam::Sha256Hex(sam::ComputeFileSha256(std::filesystem::canonical("/proc/self/exe")))},
      {"workload", kQualificationWorkload}, {"runs", nlohmann::ordered_json::array()}};
    });
    const auto& circuit = *circuit_storage;
    const auto& task = *task_storage;
    // Both actual ScaLAPACK and local LAPACK core paths, with full and truncated
    // retention. QR/LQ, core contraction, folded transform and reverse ownership
    // are checked through the independent reconstructed-state reference.
    for (const bool local : {false, true}) {
      for (const bool truncate : {false, true}) {
        std::size_t retained = 0;
        const auto state = ExecuteOccurrence(truncate, ranks, fixture, circuit,
            task, inventory, quota, resources, placement, backends, *transport,
            &checks, &retained, HostileMutation::kNone, MPI_COMM_WORLD, local);
        PrepareQualificationFixture(MPI_COMM_WORLD, "installation-state-proof", [&] {
        nlohmann::ordered_json values = nlohmann::ordered_json::array();
        for (const auto value : state) values.push_back({value.real(), value.imag()});
        proof["runs"].push_back({{"local_core", local}, {"truncated", truncate},
          {"retained_rank", retained}, {"normalized_state", std::move(values)}});
        });
      }
    }
    int all_failures = 0;
    MPI_Allreduce(&checks.failures, &all_failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (all_failures != 0) throw std::runtime_error("independent numerical checks failed");
    PrepareQualificationFixture(MPI_COMM_WORLD, "installation-publish", [&] {
    proof["assertions_per_rank"] = g_assertions;
    proof["failures"] = all_failures;
    const auto bytes = proof.dump(2) + "\n";
    const auto digest = sam::Sha256Hex(sam::ComputeSha256(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    // Qualification() is called only after every real workload and rank agrees.
    const auto manifest = sam::platform::BuildGenericMpiQualificationManifest(
        Qualification(ranks, "sha256-" + digest));
    if (rank == 0) { Publish(argv[2], bytes); Publish(argv[4], manifest); }
    });
  } catch (const std::exception& error) {
    std::cerr << "qualification rank " << rank << ": " << error.what() << '\n';
    failed = 1;
  }
  int any = 0;
  MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) std::cout << "X86_QUALIFICATION failures=" << any << '\n';
  MPI_Finalize();
  return any;
}
