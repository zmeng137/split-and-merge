#include "app/sam_job_cli.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace sam::app {
namespace {

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("SAM job CLI: " + message);
}

void RequireAbsolute(
    const std::optional<std::filesystem::path> &path,
    const char *label) {
  if (path.has_value() && !path->is_absolute()) {
    Invalid(std::string(label) + " must be absolute");
  }
}

}  // namespace

std::optional<std::filesystem::path> FindSamJobProfileRootBeforeMpiInit(
    const int argc, char **argv) {
  std::optional<std::filesystem::path> root;
  for (int index = 1; index < argc; index += 2) {
    if (argv == nullptr || argv[index] == nullptr ||
        std::string(argv[index]) != "--performance-profile-root") {
      continue;
    }
    if (root.has_value()) Invalid("option is duplicated");
    if (index + 1 >= argc || argv[index + 1] == nullptr ||
        argv[index + 1][0] == '\0') {
      Invalid("option or value is empty");
    }
    root.emplace(argv[index + 1]);
    if (!root->is_absolute()) {
      Invalid("performance profile root must be absolute");
    }
  }
  return root;
}

SamJobCli ParseSamJobCli(const int argc, char **argv) {
  if (argc < 3 || argc % 2 == 0) {
    Invalid("usage: sam-job --job <path> [internal absolute-path options]");
  }

  std::optional<std::filesystem::path> job_path;
  std::optional<std::filesystem::path> layer_gate_root;
  std::optional<std::filesystem::path> platform_context;
  std::optional<std::filesystem::path> environment_profile;
  std::optional<std::filesystem::path> thread_context;
  std::optional<std::filesystem::path> thread_catalog;
  std::optional<std::filesystem::path> thread_launch_plan;
  std::optional<std::filesystem::path> performance_profile_root;
  for (int index = 1; index < argc; index += 2) {
    if (argv[index] == nullptr || argv[index + 1] == nullptr ||
        argv[index][0] == '\0' || argv[index + 1][0] == '\0') {
      Invalid("option or value is empty");
    }
    const std::string name = argv[index];
    const std::filesystem::path value = argv[index + 1];
    auto assign = [&](std::optional<std::filesystem::path> *target) {
      if (target->has_value()) Invalid("option is duplicated");
      target->emplace(value);
    };
    if (name == "--job") {
      assign(&job_path);
    } else if (name == "--layer-gate-root") {
      assign(&layer_gate_root);
    } else if (name == "--platform-context") {
      assign(&platform_context);
    } else if (name == "--environment-profile") {
      assign(&environment_profile);
    } else if (name == "--thread-context") {
      assign(&thread_context);
    } else if (name == "--thread-catalog") {
      assign(&thread_catalog);
    } else if (name == "--thread-launch-plan") {
      assign(&thread_launch_plan);
    } else if (name == "--performance-profile-root") {
      assign(&performance_profile_root);
    } else {
      Invalid("option is unknown");
    }
  }
  if (!job_path.has_value()) Invalid("job path is required");
  RequireAbsolute(layer_gate_root, "layer gate root");
  RequireAbsolute(platform_context, "platform context");
  RequireAbsolute(environment_profile, "environment profile");
  RequireAbsolute(thread_context, "thread context");
  RequireAbsolute(thread_catalog, "thread catalog");
  RequireAbsolute(thread_launch_plan, "thread launch plan");
  RequireAbsolute(performance_profile_root, "performance profile root");

  const bool has_any_preflight =
      platform_context.has_value() || environment_profile.has_value() ||
      thread_context.has_value() || thread_catalog.has_value() ||
      thread_launch_plan.has_value();
  std::optional<sam::platform::ThreadRuntimePreflightPaths> preflight;
  if (has_any_preflight) {
    if (!platform_context.has_value() || !thread_launch_plan.has_value()) {
      Invalid("platform context and launch plan are required together");
    }
    if (environment_profile.has_value()) {
      if (thread_context.has_value()) {
        Invalid("current profile-bound preflight rejects thread context");
      }
    } else if (!thread_context.has_value() || !thread_catalog.has_value()) {
      Invalid("legacy preflight requires thread context and catalog");
    }
    preflight.emplace(sam::platform::ThreadRuntimePreflightPaths{
        *platform_context, *thread_launch_plan, environment_profile,
        thread_context, thread_catalog});
  }
  return {*job_path, std::move(layer_gate_root), std::move(preflight),
          std::move(performance_profile_root)};
}

}  // namespace sam::app
