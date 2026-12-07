#include "platforms/lingsheng/job_plan_json.h"

#include "platforms/lingsheng/resource_plan_json.h"
#include "core/local_errors.h"

namespace sam::lingsheng {
namespace {
using Json = nlohmann::ordered_json;
constexpr char kSchema[] = "sam.lingsheng.job_plan.v1";

void Require(bool valid, const char* message) {
  if (!valid) throw local::LocalInputError(message);
}

Json ResumeBlocks(const std::vector<distributed::LogicalBlockRecord>& blocks) {
  auto result = Json::array();
  for (const auto& b : blocks) {
    result.push_back({{"block_id", b.block_id}, {"physical_site_ids", b.physical_site_ids},
                      {"extents", b.extents}});
  }
  return result;
}
}

Json JobPlanToJson(const PlannedSamJob& plan) {
  Require(plan.resume_checkpoint.has_value() == !plan.resume_blocks.empty(),
          "resume launch plan requires both a checkpoint path and its geometry");
  Json document{
      {"schema", kSchema}, {"input", plan.input_document},
      {"deployment", ResourcePlanRequestToJson(plan.deployment_request)},
      {"job", plan.job.canonical_document}, {"resources", ResourcePlanToJson(plan.resources)},
      {"diagnostic_retention", plan.diagnostic_retention},
      {"resume_blocks", ResumeBlocks(plan.resume_blocks)},
      {"resume_checkpoint", plan.resume_checkpoint
          ? Json(plan.resume_checkpoint->generic_string()) : Json(nullptr)}};
  // Only imported-file plans gain this computed field; legacy plans retain
  // byte-compatible shape. Verification rebuilds it from the authenticated input.
  if (plan.job.qsim_import_receipt || plan.job.qasm_import_receipt)
    document["circuit_summary"] = {{"num_sites",plan.job.circuit.num_sites},
                                    {"layer_count",plan.job.circuit.layers.size()}};
  document["transitions"] = Json::array();
  for (const auto& t : plan.transitions) {
    document["transitions"].push_back({
        {"source_partition", t.source_partition}, {"target_partition", t.target_partition},
        {"split_stage_id", t.split_stage_id}, {"merge_stage_id", t.merge_stage_id},
        {"source_task_ids", t.source_task_ids}, {"target_task_ids", t.target_task_ids},
        {"target_storage_ids", t.target_storage_ids}});
  }
  document["storage_bindings"] = Json::array();
  for (const auto& binding : plan.storage_bindings) {
    document["storage_bindings"].push_back(
        {{"physical_site_ids", binding.physical_site_ids}, {"storage_id", binding.storage_id}});
    if (!binding.partition_widths.empty())
      document["storage_bindings"].back()["partition_widths"] = binding.partition_widths;
  }
  return document;
}

PlannedSamJob JobPlanFromJson(const Json& document, const std::filesystem::path& artifact_path) {
  Require(document.is_object() && document.at("schema") == kSchema &&
              document.at("diagnostic_retention").is_boolean() &&
              document.at("resume_blocks").is_array(),
          "invalid LingSheng job plan schema");
  std::vector<distributed::LogicalBlockRecord> resume;
  for (const auto& b : document.at("resume_blocks")) {
    resume.push_back({b.at("block_id").get<std::size_t>(),
                      b.at("physical_site_ids").get<std::vector<std::size_t>>(),
                      b.at("extents").get<std::array<std::size_t, 3>>()});
  }
  // Pre-alignment artifacts authenticate the original contiguous-slab policy.
  // Rebuild that policy rather than rewriting their frozen budgets/owners.
  // The complete canonical comparison below still rejects field removal from
  // a new artifact when any derived slice, budget, or assignment differs.
  bool aligned=false;
  const auto& frozen_request=document.at("resources").at("request");
  if(frozen_request.contains("resident"))
    for(const auto& binding:frozen_request.at("resident").at("storage_bindings"))
      aligned=aligned || binding.contains("physical_alignment");
  auto rebuilt = BuildJobResourcePlan(
      document.at("input"), artifact_path,
      ResourcePlanRequestFromJson(document.at("deployment")),
      document.at("diagnostic_retention").get<bool>(), resume, aligned, frozen_request.contains("resident") &&
          frozen_request.at("resident").value("balanced_outputs",false),
      frozen_request.contains("native_resident_memory")?frozen_request.at("native_resident_memory").at("version").get<std::uint64_t>():1,
      frozen_request.contains("native_resident_memory") && frozen_request.at("native_resident_memory").at("version")==2
          ? frozen_request.at("native_resident_memory").at("packed_frame_elements").get<std::uint64_t>() : 0);
  if (!document.at("resume_checkpoint").is_null()) {
    const auto path = std::filesystem::path(document.at("resume_checkpoint").get<std::string>());
    Require(path.is_absolute() && path == path.lexically_normal(),
            "resume checkpoint path must be absolute and normalized");
    rebuilt.resume_checkpoint = path;
  }
  Require(JobPlanToJson(rebuilt) == document,
          "frozen job plan differs from rebuilt problem, ownership or resource assignments");
  return rebuilt;
}
}  // namespace sam::lingsheng
