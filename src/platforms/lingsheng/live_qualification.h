#ifndef SAM_LINGSHENG_LIVE_QUALIFICATION_H_
#define SAM_LINGSHENG_LIVE_QUALIFICATION_H_
#include "platforms/lingsheng/resource_plan.h"
#include "platforms/lingsheng/authenticated_swap_resources.h"
#include "runtime/donau_resource_facts.h"
#include "runtime/generic_mpi_qualification.h"
#include "runtime/product_platform_build_identity.h"
#include <string_view>
#include <map>
#include <set>

namespace sam::lingsheng {
/** Independently observed launch identities; never read from the receipt. */
struct LiveQualificationBinding {
  std::string plan_sha256, job_sha256, sam_binary_sha256;
  std::string qualifier_binary_sha256, ccs_job_id;
};

/** Derive exact communicator groups after checking observed allocation facts.
 * A task may use fewer ranks per node than the uniform world allocation.
 */
using LiveQualificationGroupSet=std::set<std::pair<std::vector<std::uint64_t>,std::array<std::size_t,2>>>;
LiveQualificationGroupSet
LiveQualificationGroups(const ResourcePlan& plan,
    const std::vector<platform::DonauRankResourceFacts>& live_facts);
LiveQualificationGroupSet LiveQualificationGroups(const AuthenticatedSwapResources&,
    const std::vector<platform::DonauRankResourceFacts>&);
/** Exact core-only thread/tile policies attached to one ordered rank/grid. */
std::set<std::array<std::uint64_t,2>> LiveCoreQualificationPolicies(
    const ResourcePlan&,const std::vector<std::uint64_t>&,
    std::array<std::size_t,2> grid);

/** Verify an explicit numerical or runtime-binding receipt and current identities.
 * The returned object is authority for this world's complete context only.
 * Checksums provide integrity, not digital signatures or universal shape proof.
 */
platform::VerifiedGenericMpiQualification VerifyLiveQualificationReceipt(
    std::string_view receipt, const LiveQualificationBinding& expected,
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& live_facts,
    const ResourcePlan& plan);
platform::VerifiedGenericMpiQualification VerifyLiveQualificationReceipt(
    std::string_view,const LiveQualificationBinding&,
    const platform::CompiledProductPlatformDescriptor&,
    const std::vector<platform::DonauRankResourceFacts>&,const AuthenticatedSwapResources&);

/** Validate explicitly accepted historical v1 numerical evidence for this build.
 * Current allocation facts remain mandatory; returned JSON contains groups only.
 * The caller supplies the digest of the accepted immutable input bytes.
 */
std::string VerifyReusableNumericalReceipt(
    std::string_view receipt, const std::string& accepted_sha256,
    const LiveQualificationBinding& expected,
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& live_facts,
    const ResourcePlan& plan);

/** Deterministic legacy-format proof derived only from validated measurements. */
std::string LiveQualificationManifest(
    const platform::CompiledProductPlatformDescriptor& compiled,
    std::size_t ranks, std::array<std::size_t, 2> grid,
    const std::string& receipt_sha256);
/** Runtime facts binding only; numerical checks are explicitly not run. */
std::string LiveRuntimeBindingManifest(
    const platform::CompiledProductPlatformDescriptor& compiled,
    std::size_t ranks, std::array<std::size_t, 2> grid,
    const std::string& receipt_sha256);
}  // namespace sam::lingsheng
#endif
