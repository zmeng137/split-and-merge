#ifndef SAM_PLATFORM_LINGSHENG_PLATFORM_CONTEXT_LOADER_H_
#define SAM_PLATFORM_LINGSHENG_PLATFORM_CONTEXT_LOADER_H_

#include "platform/donau_resource_facts.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/product_platform_build_identity.h"
#include "platform/product_platform_context.h"

#include <mpi.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sam::platform {

class VerifiedThreadRuntimePreflight;

/// Optional deployment verifier. Implementations validate receipts against
/// independently observed launch identities and live facts, without MPI calls.
class ProductPlatformLiveQualificationVerifier {
 public:
  virtual ~ProductPlatformLiveQualificationVerifier() = default;
  virtual std::uint64_t fingerprint() const noexcept = 0;
  virtual VerifiedGenericMpiQualification Verify(
      const CompiledProductPlatformDescriptor&,
      const std::vector<DonauRankResourceFacts>&) const = 0;
};

/// One verified selector result retained unchanged as prepared authority.
using ProductPlatformThreadSelectionReceipt = RankThreadBudgetSelection;

class PreparedProductPlatformValidation;

/// Verified document plus compiled/live matching evidence. This value is not
/// an execution authority; only FinalizeProductPlatformValidation can create
/// an authorized prepared value.
class CollectiveProductPlatformValidationCandidate final {
 public:
  CollectiveProductPlatformValidationCandidate(
      const CollectiveProductPlatformValidationCandidate &) = default;
  CollectiveProductPlatformValidationCandidate &operator=(
      const CollectiveProductPlatformValidationCandidate &) = default;
  CollectiveProductPlatformValidationCandidate(
      CollectiveProductPlatformValidationCandidate &&other) noexcept;
  CollectiveProductPlatformValidationCandidate &operator=(
      CollectiveProductPlatformValidationCandidate &&other) noexcept;

  ProductPlatformValidationKind kind() const;
  const std::string &legacy_manifest() const;
  const VerifiedCompleteProductPlatformContext &complete_context() const;

 private:
  explicit CollectiveProductPlatformValidationCandidate(
      std::shared_ptr<const ProductPlatformValidation> validation) noexcept
      : validation_(std::move(validation)) {}

  friend CollectiveProductPlatformValidationCandidate
  BuildCollectiveProductPlatformValidationCandidate(
      MPI_Comm, const ProductPlatformValidation &,
      const CompiledProductPlatformDescriptor &,
      const std::vector<DonauRankResourceFacts> &);
  friend PreparedProductPlatformValidation FinalizeProductPlatformValidation(
      MPI_Comm, const CollectiveProductPlatformValidationCandidate &,
      const RankThreadBudgetSelection &);
  friend PreparedProductPlatformValidation FinalizeProductPlatformValidation(
      MPI_Comm, const CollectiveProductPlatformValidationCandidate &,
      const VerifiedThreadRuntimePreflight &);

  const ProductPlatformValidation &validation_value() const;

  std::shared_ptr<const ProductPlatformValidation> validation_;
};

enum class PreparedProductPlatformValidationKind {
  kNone,
  kLegacyGenericMpiQualification,
  kCompleteProductPlatformContext,
};

/// Final collective execution authority. Construction is restricted to the
/// finalizer so a candidate can never authorize formal execution by itself.
class PreparedProductPlatformValidation final {
 public:
  PreparedProductPlatformValidation() noexcept
      : kind_(PreparedProductPlatformValidationKind::kNone),
        authorized_(false),
        validation_(nullptr),
        thread_selection_{},
        validation_identity_() {}
  PreparedProductPlatformValidation(
      const PreparedProductPlatformValidation &) = default;
  PreparedProductPlatformValidation &operator=(
      const PreparedProductPlatformValidation &) = default;
  PreparedProductPlatformValidation(
      PreparedProductPlatformValidation &&other) noexcept;
  PreparedProductPlatformValidation &operator=(
      PreparedProductPlatformValidation &&other) noexcept;

  PreparedProductPlatformValidationKind kind() const noexcept {
    return kind_;
  }
  bool formal_product_execution_authorized() const noexcept {
    return authorized_ && validation_ &&
           kind_ != PreparedProductPlatformValidationKind::kNone;
  }
  const VerifiedCompleteProductPlatformContext &complete_context() const;
  const ProductPlatformThreadSelectionReceipt &thread_selection() const;
  const std::string &validation_identity() const noexcept {
    return validation_identity_;
  }

 private:
  PreparedProductPlatformValidation(
      PreparedProductPlatformValidationKind kind, bool authorized,
      std::shared_ptr<const ProductPlatformValidation> validation,
      ProductPlatformThreadSelectionReceipt thread_selection,
      std::string validation_identity) noexcept
      : kind_(kind),
        authorized_(authorized),
        validation_(std::move(validation)),
        thread_selection_(std::move(thread_selection)),
        validation_identity_(std::move(validation_identity)) {}

  friend PreparedProductPlatformValidation FinalizeProductPlatformValidation(
      MPI_Comm, const CollectiveProductPlatformValidationCandidate &,
      const RankThreadBudgetSelection &);
  friend PreparedProductPlatformValidation FinalizeProductPlatformValidation(
      MPI_Comm, const CollectiveProductPlatformValidationCandidate &,
      const VerifiedThreadRuntimePreflight &);

  void ResetMovedFrom() noexcept;

  PreparedProductPlatformValidationKind kind_;
  bool authorized_;
  std::shared_ptr<const ProductPlatformValidation> validation_;
  ProductPlatformThreadSelectionReceipt thread_selection_;
  std::string validation_identity_;
};

CollectiveProductPlatformValidationCandidate
BuildCollectiveProductPlatformValidationCandidate(
    MPI_Comm world, const ProductPlatformValidation &validation,
    const CompiledProductPlatformDescriptor &compiled,
    const std::vector<DonauRankResourceFacts> &rank_facts);

CollectiveProductPlatformValidationCandidate
LoadCollectiveProductPlatformValidationCandidate(
    MPI_Comm world, const std::filesystem::path &path,
    std::optional<std::size_t> scheduler_allocation_limit_bytes,
    std::optional<std::size_t> requested_cap_bytes_per_rank,
    const ProductPlatformLiveQualificationVerifier* live_verifier = nullptr);

#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
void ResetPlatformContextSchedulerLimitObservationForTest() noexcept;
std::optional<std::size_t>
PlatformContextSchedulerLimitObservationForTest() noexcept;
#endif

PreparedProductPlatformValidation FinalizeProductPlatformValidation(
    MPI_Comm world,
    const CollectiveProductPlatformValidationCandidate &candidate,
    const RankThreadBudgetSelection &local_thread_selection);

/// Additive path for an exact external catalog/plan that passed live preflight.
/// The legacy and baked T=1 finalizer above remain unchanged.
PreparedProductPlatformValidation FinalizeProductPlatformValidation(
    MPI_Comm world,
    const CollectiveProductPlatformValidationCandidate &candidate,
    const VerifiedThreadRuntimePreflight &thread_preflight);

/// Publishes exact canonical context bytes with exclusive ownership, durable
/// file and directory sync, and exact readback. A failed owned publication is
/// removed and the parent directory is synchronized before rethrowing.
void PublishProductPlatformContextDocumentExclusive(
    const std::filesystem::path &path, std::string_view document);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_LINGSHENG_PLATFORM_CONTEXT_LOADER_H_
