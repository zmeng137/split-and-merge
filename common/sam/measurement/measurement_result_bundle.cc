#include "measurement/measurement_result_bundle.h"

#include "contracts/sha256.h"
#include "local/local_errors.h"
#include "platform/result_directory_publication.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace sam::measurement {
namespace {

namespace fs = std::filesystem;

constexpr char kManifestSchema[] = "sam.measurement_manifest.v1";
constexpr char kStatusSchema[] = "sam.measurement_status.v1";
std::atomic<std::uint64_t> g_staging_counter{0};

#if defined(SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS) && \
    SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS == 1
std::atomic<MeasurementBundleTestFault> g_fault{
    MeasurementBundleTestFault::kNone};
#endif

std::string JsonBytes(const nlohmann::ordered_json &document) {
  return document.dump() + "\n";
}

struct WrittenPayload final {
  std::string name;
  std::uint64_t bytes;
  std::string sha256;
#if defined(__linux__)
  struct stat identity {};
#endif
};

WrittenPayload WriteFile(const fs::path &path, const std::string &bytes,
                         std::string digest = {}) {
  if (digest.empty()) digest = sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
  WrittenPayload receipt{path.filename().string(), bytes.size(), std::move(digest)
#if defined(__linux__)
      , {}
#endif
  };
#if defined(__linux__)
  int descriptor = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0666);
  if (descriptor < 0) throw std::runtime_error("cannot create measurement payload");
  try {
    for (std::size_t offset=0; offset<bytes.size();) {
      const auto count = std::min<std::size_t>(bytes.size()-offset, 1U<<20U);
      const auto written = ::write(descriptor, bytes.data()+offset, count);
      if (written < 0 && errno == EINTR) continue;
      if (written <= 0) throw std::runtime_error("cannot write measurement payload");
      offset += static_cast<std::size_t>(written);
    }
    if (::fstat(descriptor, &receipt.identity) != 0 ||
        !S_ISREG(receipt.identity.st_mode) ||
        receipt.identity.st_size < 0 ||
        static_cast<std::uint64_t>(receipt.identity.st_size) != receipt.bytes)
      throw std::runtime_error("cannot identify written measurement payload");
    const int status = ::close(descriptor);
    descriptor = -1;
    if (status != 0) throw std::runtime_error("cannot close measurement payload");
  } catch (...) {
    if (descriptor >= 0) ::close(descriptor);
    throw;
  }
#else
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("cannot create measurement payload");
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  output.close();
  if (!output) throw std::runtime_error("cannot write measurement payload");
#endif
  return receipt;
}

void VerifyWrittenPayload(const fs::path& directory, const WrittenPayload& receipt) {
  const auto path = directory / receipt.name;
#if defined(__linux__)
  struct stat now {};
  const auto& before = receipt.identity;
  if (::lstat(path.c_str(), &now) != 0 || !S_ISREG(now.st_mode) ||
      now.st_dev != before.st_dev || now.st_ino != before.st_ino ||
      now.st_mode != before.st_mode || now.st_size != before.st_size ||
      now.st_mtim.tv_sec != before.st_mtim.tv_sec || now.st_mtim.tv_nsec != before.st_mtim.tv_nsec ||
      now.st_ctim.tv_sec != before.st_ctim.tv_sec || now.st_ctim.tv_nsec != before.st_ctim.tv_nsec)
#else
  if (fs::is_symlink(fs::symlink_status(path)) || !fs::is_regular_file(path) ||
      fs::file_size(path) != receipt.bytes ||
      sam::Sha256Hex(sam::ComputeFileSha256(path)) != receipt.sha256)
#endif
    throw local::LocalInputError("written measurement payload changed before publication");
}

nlohmann::ordered_json ReadJson(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw local::LocalInputError("measurement bundle JSON is missing");
  }
  try {
    nlohmann::ordered_json result;
    input >> result;
    return result;
  } catch (const std::exception &) {
    throw local::LocalInputError("measurement bundle JSON is invalid");
  }
}

std::string Sha256Bytes(const std::string &bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

nlohmann::ordered_json FileRecord(const WrittenPayload& receipt) {
  return {{"name", receipt.name},
          {"bytes", receipt.bytes},
          {"sha256", receipt.sha256}};
}

bool IsSha256Hex(const std::string &value) noexcept {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](const unsigned char byte) {
           return std::isdigit(byte) != 0 || (byte >= 'a' && byte <= 'f');
         });
}

void RequireRegularNonSymlink(const fs::path &path) {
  std::error_code error;
  const auto status = fs::symlink_status(path, error);
  if (error || fs::is_symlink(status) || !fs::is_regular_file(status)) {
    throw local::LocalInputError(
        "measurement bundle payload must be a regular non-symlink file");
  }
}

std::uint64_t CountAndValidateSamples(const fs::path &path,
                                      const std::size_t bit_count) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw local::LocalInputError("measurement sample payload is missing");
  }
  std::uint64_t line_count = 0;
  std::string line;
  while (std::getline(input, line)) {
    if (line.size() != bit_count ||
        !std::all_of(line.begin(), line.end(),
                     [](const char bit) { return bit == '0' || bit == '1'; })) {
      throw local::LocalInputError(
          "measurement sample payload has an invalid bitstring");
    }
    ++line_count;
  }
  if (input.bad()) {
    throw local::LocalInputError("measurement sample payload cannot be read");
  }
  if (fs::file_size(path) == 0) {
    throw local::LocalInputError("measurement sample payload is empty");
  }
  input.clear();
  input.seekg(-1, std::ios::end);
  char final_byte = 0;
  input.get(final_byte);
  if (!input || final_byte != '\n') {
    throw local::LocalInputError(
        "measurement sample payload must end at a line boundary");
  }
  return line_count;
}

fs::path NewStagingPath(const fs::path &destination) {
  const auto counter = g_staging_counter.fetch_add(1, std::memory_order_relaxed);
  const auto tick =
      std::chrono::steady_clock::now().time_since_epoch().count();
  return destination.parent_path() /
         ("." + destination.filename().string() + ".stage7-staging-" +
          std::to_string(tick) + "-" + std::to_string(counter));
}

std::string MeasurementRunId(const fs::path &destination,
                             const fs::path &staging,
                             const MeasurementRunResult &result,
                             const nlohmann::ordered_json &runtime) {
  const nlohmann::ordered_json identity{
      {"schema", "sam.measurement_run_id.seed.v1"},
      {"source_provenance", result.scientific_result.value("source_provenance", nlohmann::ordered_json(nullptr))},
      {"source_bundle_sha256",
       result.scientific_result.at("source_bundle_sha256")},
      {"request_fingerprint",
       result.scientific_result.at("request_fingerprint")},
      {"runtime", runtime},
      {"destination", destination.lexically_normal().generic_string()},
      {"staging_nonce", staging.filename().generic_string()}};
  return Sha256Bytes(JsonBytes(identity));
}

#if defined(__linux__)
std::string PublicationError(const char *operation, const int error) {
  return std::string(operation) + " errno=" + std::to_string(error) +
         " (" + std::error_code(error, std::generic_category()).message() + ")";
}

/// Keep the destination reserved; the manifest is the commit-last payload.
void RenameWithReservation(const fs::path &source, const fs::path &destination,
                           const int original_error) {
  try {
    platform::result_publication::PublishByLinks(source, destination, "measurement_manifest.json");
  } catch (const std::system_error& error) {
    if (error.code() == std::errc::file_exists)
      throw local::LocalInputError("measurement destination already exists: " + std::string(error.what()));
    throw std::runtime_error("cannot publish measurement bundle: " +
        PublicationError("renameat2", original_error) + "; " + error.what());
  }
}
#endif

void RenameNoReplace(const fs::path &source, const fs::path &destination) {
#if defined(__linux__) && defined(SYS_renameat2)
  if (::syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD,
                destination.c_str(), RENAME_NOREPLACE) == 0) {
    return;
  }
  const int error = errno;
  if (error == EEXIST) {
    throw local::LocalInputError("measurement destination already exists");
  }
  if (error == EINVAL || error == ENOSYS || error == EOPNOTSUPP) {
    RenameWithReservation(source, destination, error);
    return;
  }
  throw std::runtime_error("cannot publish measurement bundle atomically: " +
                           PublicationError("renameat2", error));
#elif defined(__linux__)
  RenameWithReservation(source, destination, ENOSYS);
#elif defined(_WIN32)
  if (::MoveFileExW(source.c_str(), destination.c_str(),
                    MOVEFILE_WRITE_THROUGH) != 0) {
    return;
  }
  if (::GetLastError() == ERROR_ALREADY_EXISTS ||
      ::GetLastError() == ERROR_FILE_EXISTS) {
    throw local::LocalInputError("measurement destination already exists");
  }
  throw std::runtime_error("cannot publish measurement bundle atomically");
#else
  if (fs::exists(destination)) {
    throw local::LocalInputError("measurement destination already exists");
  }
  std::error_code error;
  fs::rename(source, destination, error);
  if (error) {
    throw std::runtime_error("cannot publish measurement bundle atomically");
  }
#endif
}

void ValidateRunForPublication(const MeasurementRunResult &result,
                               const MeasurementRequest &request,
                               const MeasurementSnapshot &snapshot,
                               const nlohmann::ordered_json &runtime) {
  if (!std::isfinite(result.measured_norm2) || result.measured_norm2 <= 0.0) {
    throw local::NumericalFailure(
        "failed scientific measurement cannot be published");
  }
  bool consistent = false;
  try {
    const auto &scientific = result.scientific_result;
    consistent =
        scientific.is_object() &&
        scientific.value("schema", std::string{}) ==
            "sam.measurement_result.v1" &&
        scientific.value("source_bundle_sha256", std::string{}) ==
            snapshot.source_bundle_sha256() &&
        (!snapshot.resident() || scientific.at("source_provenance") == snapshot.source_provenance()) &&
        scientific.value("request_fingerprint", UINT64_C(0)) ==
            MeasurementRequestFingerprint(request) &&
        scientific.at("bit_order_site_ids") ==
            nlohmann::ordered_json(snapshot.bit_order_site_ids()) &&
        scientific.value("operator_convention", std::string{}) ==
            "spin_half" &&
        scientific.at("measured_norm2").get<double>() ==
            result.measured_norm2 &&
        runtime.is_object() &&
        runtime.value("schema", std::string{}) ==
            "sam.measurement_runtime.v1";
    if (result.sampling.has_value()) {
      const auto &sampling = scientific.at("sampling");
      consistent = consistent && sampling.is_object() &&
                   sampling.at("shots").get<std::uint64_t>() ==
                       result.sampling->bitstrings.size() &&
                   sampling.at("effective_seed").get<std::uint64_t>() ==
                       result.sampling->effective_seed &&
                   sampling.at("rng_version").get<std::string>() ==
                       result.sampling->rng_version;
    } else {
      consistent = consistent && scientific.at("sampling").is_null();
    }
  } catch (const std::exception &) {
    consistent = false;
  }
  if (!consistent) {
    throw local::LocalInputError(
        "measurement publication inputs are inconsistent");
  }
}

struct PublicationView final {
  const nlohmann::ordered_json &manifest, &status, &result;
  const std::vector<WrittenPayload>& files;
  std::size_t sample_count;
};

void VerifyMeasurementResultBundleImpl(const fs::path &destination,
                                      const PublicationView* publication = nullptr) {
  if (publication) {
    for (const auto& file : publication->files) VerifyWrittenPayload(destination, file);
  }
  std::error_code directory_error;
  const auto directory_status = fs::symlink_status(destination, directory_error);
  if (directory_error || fs::is_symlink(directory_status) ||
      !fs::is_directory(directory_status)) {
    throw local::LocalInputError(
        "measurement result must be a real directory");
  }
  RequireRegularNonSymlink(destination / "measurement_manifest.json");
  RequireRegularNonSymlink(destination / "status.json");
  RequireRegularNonSymlink(destination / "measurement_result.json");
  const auto manifest = publication ? publication->manifest : ReadJson(destination / "measurement_manifest.json");
  const auto status = publication ? publication->status : ReadJson(destination / "status.json");
  const auto result = publication ? publication->result : ReadJson(destination / "measurement_result.json");
  if (!manifest.is_object() || !status.is_object() || !result.is_object() ||
      manifest.value("schema", std::string{}) != kManifestSchema ||
      status.value("schema", std::string{}) != kStatusSchema ||
      result.value("schema", std::string{}) != "sam.measurement_result.v1" ||
      !status.value("scientific_output", false) ||
      !manifest.contains("files") || !manifest.at("files").is_array() ||
      !manifest.contains("runtime") || !manifest.at("runtime").is_object() ||
      manifest.at("runtime").value("schema", std::string{}) !=
          "sam.measurement_runtime.v1") {
    throw local::LocalInputError("measurement bundle schema/status is invalid");
  }

  const std::string run_id =
      manifest.at("measurement_run_id").get<std::string>();
  const std::string status_name = status.at("status").get<std::string>();
  const bool completed_with_warnings =
      status_name == "CompletedWithWarnings";
  if (!IsSha256Hex(run_id) ||
      (status_name != "Complete" && !completed_with_warnings) ||
      status.at("measurement_run_id").get<std::string>() != run_id ||
      result.at("measurement_run_id").get<std::string>() != run_id ||
      status.at("source_completed_with_warnings").get<bool>() !=
          completed_with_warnings ||
      manifest.at("source_completed_with_warnings").get<bool>() !=
          completed_with_warnings ||
      result.at("source_completed_with_warnings").get<bool>() !=
          completed_with_warnings ||
      result.at("runtime") != manifest.at("runtime") ||
      result.value("operator_convention", std::string{}) != "spin_half" ||
      !result.contains("bit_order_site_ids") ||
      !result.at("bit_order_site_ids").is_array() ||
      result.at("bit_order_site_ids").empty()) {
    throw local::LocalInputError("measurement bundle identities are invalid");
  }
  const double norm2 = result.at("measured_norm2").get<double>();
  if (!std::isfinite(norm2) || norm2 <= 0.0) {
    throw local::LocalInputError("measurement result norm is invalid");
  }
  std::set<std::uint64_t> site_ids;
  for (const auto &site : result.at("bit_order_site_ids")) {
    if (!site.is_number_unsigned() ||
        !site_ids.insert(site.get<std::uint64_t>()).second) {
      throw local::LocalInputError("measurement result bit order is invalid");
    }
  }

  if (!result.contains("sampling") ||
      (!result.at("sampling").is_null() &&
       !result.at("sampling").is_object())) {
    throw local::LocalInputError("measurement sampling metadata is invalid");
  }
  const bool has_samples = result.at("sampling").is_object();
  std::set<std::string> required_payloads{"measurement_result.json",
                                          "status.json"};
  if (has_samples) required_payloads.insert("samples.txt");

  std::map<std::string, nlohmann::ordered_json> file_records;
  for (const auto &entry : manifest.at("files")) {
    if (!entry.is_object() || entry.size() != 3 ||
        !entry.contains("name") || !entry.at("name").is_string() ||
        !entry.contains("bytes") || !entry.at("bytes").is_number_unsigned() ||
        !entry.contains("sha256") || !entry.at("sha256").is_string()) {
      throw local::LocalInputError("measurement manifest entry is invalid");
    }
    const std::string name = entry.at("name").get<std::string>();
    const std::string sha256 = entry.at("sha256").get<std::string>();
    if (required_payloads.count(name) != 1 || !IsSha256Hex(sha256) ||
        !file_records.emplace(name, entry).second) {
      throw local::LocalInputError("measurement manifest filename is invalid");
    }
    const fs::path path = destination / name;
    RequireRegularNonSymlink(path);
    bool payload_matches = false;
    if (publication) {
      const auto written = std::find_if(publication->files.begin(), publication->files.end(),
          [&](const WrittenPayload& file) { return file.name == name; });
      payload_matches = written != publication->files.end() &&
          written->bytes == entry.at("bytes").get<std::uint64_t>() && written->sha256 == sha256;
    } else {
      payload_matches = fs::file_size(path) == entry.at("bytes").get<std::uint64_t>() &&
          sam::Sha256Hex(sam::ComputeFileSha256(path)) == sha256;
    }
    if (!payload_matches) {
      throw local::LocalInputError("measurement payload hash/size mismatch");
    }
  }
  if (file_records.size() != required_payloads.size()) {
    throw local::LocalInputError("measurement manifest payload set is invalid");
  }

  std::set<std::string> actual;
  for (const auto &entry : fs::directory_iterator(destination)) {
    const auto entry_status = entry.symlink_status();
    if (fs::is_symlink(entry_status) || !fs::is_regular_file(entry_status)) {
      throw local::LocalInputError(
          "measurement bundle contains a non-file entry");
    }
    actual.insert(entry.path().filename().string());
  }
  std::set<std::string> expected = required_payloads;
  expected.insert("measurement_manifest.json");
  if (result.value("source_provenance", nlohmann::ordered_json(nullptr)) !=
      manifest.value("source_provenance", nlohmann::ordered_json(nullptr)) || actual != expected ||
      result.value("source_bundle_sha256", std::string{}) !=
          manifest.value("source_bundle_sha256", std::string{}) ||
      result.value("request_fingerprint", UINT64_C(0)) !=
          manifest.value("request_fingerprint", UINT64_C(1))) {
    throw local::LocalInputError("measurement bundle contents are detached");
  }

  if (has_samples) {
    const auto &sampling = result.at("sampling");
    const auto &samples_file = sampling.at("samples_file");
    if (!sampling.contains("shots") ||
        !sampling.at("shots").is_number_unsigned() ||
        !sampling.contains("effective_seed") ||
        !sampling.at("effective_seed").is_number_unsigned() ||
        !sampling.contains("rng_version") ||
        !sampling.at("rng_version").is_string() ||
        !samples_file.is_object() || samples_file.size() != 3 ||
        samples_file.value("name", std::string{}) != "samples.txt" ||
        !samples_file.contains("line_count") ||
        !samples_file.at("line_count").is_number_unsigned() ||
        !samples_file.contains("sha256") ||
        !samples_file.at("sha256").is_string()) {
      throw local::LocalInputError("measurement sample metadata is invalid");
    }
    const std::uint64_t shots = sampling.at("shots").get<std::uint64_t>();
    const std::uint64_t line_count =
        samples_file.at("line_count").get<std::uint64_t>();
    const std::string sample_sha =
        samples_file.at("sha256").get<std::string>();
    if (shots == 0 || line_count != shots ||
        sample_sha !=
            file_records.at("samples.txt").at("sha256").get<std::string>() ||
        (publication ? publication->sample_count :
             CountAndValidateSamples(destination / "samples.txt", site_ids.size())) !=
            shots) {
      throw local::LocalInputError("measurement sample metadata is detached");
    }
  }
  if (publication) {
    for (const auto& file : publication->files) VerifyWrittenPayload(destination, file);
  }
}

}  // namespace

void PublishMeasurementResultBundle(
    const MeasurementRunResult &result, const MeasurementRequest &request,
    const MeasurementSnapshot &snapshot,
    const nlohmann::ordered_json &runtime, const fs::path &destination) {
  ValidateRunForPublication(result, request, snapshot, runtime);
  const fs::path parent = destination.parent_path().empty()
                              ? fs::path(".")
                              : destination.parent_path();
  if (destination.empty() || destination.filename().empty() ||
      !fs::is_directory(parent) || fs::exists(destination)) {
    throw local::LocalInputError(
        "measurement destination must be a new same-parent directory");
  }
  const fs::path staging = NewStagingPath(destination);
  if (!fs::create_directory(staging)) {
    throw std::runtime_error("cannot reserve measurement staging directory");
  }
  bool renamed = false;
  try {
    std::string sample_bytes;
    std::string sample_sha256;
    if (result.sampling.has_value()) {
      for (const auto &bitstring : result.sampling->bitstrings) {
        if (bitstring.size() != snapshot.bit_order_site_ids().size())
          throw local::LocalInputError("measurement sample width is invalid");
        for (const char bit : bitstring) {
          if (bit != '0' && bit != '1')
            throw local::LocalInputError("measurement sample contains an invalid bit");
          sample_bytes.push_back(bit);
        }
        sample_bytes.push_back('\n');
      }
      sample_sha256 = Sha256Bytes(sample_bytes);
    }
    const std::string run_id =
        MeasurementRunId(destination, staging, result, runtime);
    nlohmann::ordered_json published_result = result.scientific_result;
    published_result["source_provenance"] = snapshot.source_provenance();
    published_result["measurement_run_id"] = run_id;
    published_result["runtime"] = runtime;
    published_result["source_completed_with_warnings"] =
        result.completed_with_warnings;
    if (result.sampling.has_value()) {
      published_result["sampling"]["samples_file"] =
          {{"name", "samples.txt"},
           {"line_count", result.sampling->bitstrings.size()},
            {"sha256", sample_sha256}};
    }
    const std::string result_bytes = JsonBytes(published_result);
    std::vector<WrittenPayload> written;
    written.push_back(WriteFile(staging / "measurement_result.json", result_bytes));
#if defined(SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS) && \
    SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS == 1
    if (g_fault.load(std::memory_order_relaxed) ==
        MeasurementBundleTestFault::kFailAfterResultWrite) {
      throw std::runtime_error("injected measurement staging write failure");
    }
#endif

    if (result.sampling.has_value()) {
      written.push_back(WriteFile(staging / "samples.txt", sample_bytes, sample_sha256));
    }
    const std::string status_name =
        MeasurementCompletionStatusName(result.completed_with_warnings);
    const nlohmann::ordered_json status{
        {"schema", kStatusSchema},
        {"measurement_run_id", run_id},
        {"status", status_name},
        {"scientific_output", true},
        {"source_completed_with_warnings", result.completed_with_warnings}};
    const std::string status_bytes = JsonBytes(status);

    nlohmann::ordered_json files = nlohmann::ordered_json::array();
    written.push_back(WriteFile(staging / "status.json", status_bytes));
    for (const auto& file : written) files.push_back(FileRecord(file));
    const nlohmann::ordered_json manifest{
        {"schema", kManifestSchema},
        {"measurement_run_id", run_id},
        {"source_bundle_sha256", snapshot.source_bundle_sha256()},
        {"source_provenance", snapshot.source_provenance()},
        {"request_fingerprint", MeasurementRequestFingerprint(request)},
        {"source_completed_with_warnings", result.completed_with_warnings},
        {"runtime", runtime},
        {"files", std::move(files)}};
    written.push_back(WriteFile(staging / "measurement_manifest.json", JsonBytes(manifest)));
#if defined(SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS) && SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS == 1
    if (g_fault.load(std::memory_order_relaxed) == MeasurementBundleTestFault::kReplaceResultBeforeVerification) {
      fs::rename(staging / "measurement_result.json", staging / "replaced-result.json");
      static_cast<void>(WriteFile(staging / "measurement_result.json", result_bytes));
      fs::remove(staging / "replaced-result.json");
    }
#endif
    const PublicationView publication{manifest, status, published_result, written,
        result.sampling ? result.sampling->bitstrings.size() : 0};
    VerifyMeasurementResultBundleImpl(staging, &publication);
    RenameNoReplace(staging, destination);
    renamed = true;
  } catch (...) {
    if (!renamed) {
      std::error_code ignored;
      fs::remove_all(staging, ignored);
    }
    throw;
  }
}

void VerifyMeasurementResultBundle(const fs::path &destination) {
  try {
    VerifyMeasurementResultBundleImpl(destination);
  } catch (const local::LocalInputError &) {
    throw;
  } catch (const std::exception &) {
    throw local::LocalInputError("measurement bundle verification failed");
  }
}

#if defined(SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS) && \
    SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS == 1
void SetMeasurementBundleTestFault(
    const MeasurementBundleTestFault fault) noexcept {
  g_fault.store(fault, std::memory_order_relaxed);
}
#endif

}  // namespace sam::measurement
