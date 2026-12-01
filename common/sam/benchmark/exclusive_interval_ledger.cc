#include "benchmark/exclusive_interval_ledger.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace sam::benchmark {
namespace {

struct ScopeIndex final {
  ProfileScopeId scope_id;
  std::size_t record_index;
};

struct Boundary final {
  ProfileTimestampNs timestamp_ns;
  std::size_t record_index;
  bool is_end;
};

bool CheckedAdd(std::uint64_t value, std::uint64_t addend,
                std::uint64_t *result) noexcept {
  if (addend > std::numeric_limits<std::uint64_t>::max() - value) {
    return false;
  }
  *result = value + addend;
  return true;
}

bool IsKnownCategory(ExclusiveActivityCategory category) noexcept {
  return static_cast<std::size_t>(category) <
         static_cast<std::size_t>(ExclusiveActivityCategory::kCount);
}

bool IsKnownSourceSite(ProfileSourceSite source_site) noexcept {
  return static_cast<std::size_t>(source_site) <
         static_cast<std::size_t>(ProfileSourceSite::kCount);
}

ExclusiveLedgerAnalysis Invalid(ExclusiveLedgerAnalysis analysis,
                                ExclusiveLedgerError error) noexcept {
  analysis.error = error;
  return analysis;
}

std::size_t FindRecordIndex(const std::vector<ScopeIndex> &scope_indices,
                            ProfileScopeId scope_id) noexcept {
  const auto it = std::lower_bound(
      scope_indices.begin(), scope_indices.end(), scope_id,
      [](const ScopeIndex &entry, ProfileScopeId value) {
        return entry.scope_id < value;
      });
  if (it == scope_indices.end() || it->scope_id != scope_id) {
    return scope_indices.size();
  }
  return it->record_index;
}

}  // namespace

ProfileThreadToken CurrentProfileThreadToken() noexcept {
  return std::hash<std::thread::id>{}(std::this_thread::get_id());
}

ExclusiveIntervalLedger::ExclusiveIntervalLedger(
    ProfileIntervalRecord *storage, std::size_t capacity,
    ProfileThreadTokenProvider thread_token, ExclusiveCapturePolicy policy) noexcept
    : policy_(policy), storage_(storage),
      capacity_(capacity),
      thread_token_(thread_token == nullptr ? CurrentProfileThreadToken
                                            : thread_token) {}

ExclusiveIntervalLedger::ExclusiveIntervalLedger(
    ExclusiveIntervalLedger &&other) noexcept
    : policy_(other.policy_), online_(other.online_), depth_(other.depth_),
      scope_count_(other.scope_count_), last_timestamp_(other.last_timestamp_),
      storage_(other.storage_),
      capacity_(other.capacity_),
      record_count_(other.record_count_),
      active_scope_id_(other.active_scope_id_),
      window_(other.window_),
      window_open_(other.window_open_),
      overflowed_(other.overflowed_),
      recording_error_(other.recording_error_),
      thread_token_(other.thread_token_) {
  other.storage_ = nullptr;
  other.capacity_ = 0;
  other.record_count_ = 0;
  other.active_scope_id_ = kNoProfileScope;
  other.window_ = {};
  other.window_open_ = false;
  other.overflowed_ = false;
  other.recording_error_ = ExclusiveLedgerError::kMissingRoot;
  other.thread_token_ = CurrentProfileThreadToken;
}

ExclusiveIntervalLedger &ExclusiveIntervalLedger::operator=(
    ExclusiveIntervalLedger &&other) noexcept {
  if (this == &other) return *this;

  policy_ = other.policy_;
  online_ = other.online_;
  depth_ = other.depth_;
  scope_count_ = other.scope_count_;
  last_timestamp_ = other.last_timestamp_;

  storage_ = other.storage_;
  capacity_ = other.capacity_;
  record_count_ = other.record_count_;
  active_scope_id_ = other.active_scope_id_;
  window_ = other.window_;
  window_open_ = other.window_open_;
  overflowed_ = other.overflowed_;
  recording_error_ = other.recording_error_;
  thread_token_ = other.thread_token_;

  other.storage_ = nullptr;
  other.capacity_ = 0;
  other.record_count_ = 0;
  other.active_scope_id_ = kNoProfileScope;
  other.window_ = {};
  other.window_open_ = false;
  other.overflowed_ = false;
  other.recording_error_ = ExclusiveLedgerError::kMissingRoot;
  other.thread_token_ = CurrentProfileThreadToken;
  return *this;
}

void ExclusiveIntervalLedger::BeginRankProcessWindowAt(
    ProfileTimestampNs begin_ns, std::uint32_t logical_rank) noexcept {
  if (recording_error_ != ExclusiveLedgerError::kNone) return;
  if (window_open_ || record_count_ != 0 || storage_ == nullptr ||
      capacity_ == 0) {
    overflowed_ = capacity_ == 0 || storage_ == nullptr;
    recording_error_ = overflowed_ ? ExclusiveLedgerError::kCapacityOverflow
                                   : ExclusiveLedgerError::kOpenScope;
    return;
  }

  const ProfileThreadToken control_thread_token = thread_token_();
  window_ = {begin_ns, 0, logical_rank, control_thread_token};
  storage_[0] = {1,
                 kNoProfileScope,
                 begin_ns,
                 0,
                 logical_rank,
                 control_thread_token,
                 ExclusiveActivityCategory::kUnattributed,
                 ProfileSourceSite::kRankProcessRoot};
  record_count_ = 1;
  active_scope_id_ = 1;
  window_open_ = true;
  depth_ = 1;
  scope_count_ = 1;
  last_timestamp_ = begin_ns;
  online_.maximum_nesting_depth = 1;
}

ProfileScopeId ExclusiveIntervalLedger::BeginAt(
    ExclusiveActivityCategory category, ProfileSourceSite source_site,
    ProfileTimestampNs begin_ns) noexcept {
  if (recording_error_ != ExclusiveLedgerError::kNone) return kNoProfileScope;
  if (!window_open_ || active_scope_id_ == kNoProfileScope) {
    recording_error_ = ExclusiveLedgerError::kMissingRoot;
    return kNoProfileScope;
  }
  if (thread_token_() != window_.control_thread_token) {
    recording_error_ = ExclusiveLedgerError::kWrongThread;
    return kNoProfileScope;
  }
  if (!IsKnownCategory(category)) {
    recording_error_ = ExclusiveLedgerError::kUnknownCategory;
    return kNoProfileScope;
  }
  if (!IsKnownSourceSite(source_site)) {
    recording_error_ = ExclusiveLedgerError::kUnknownSourceSite;
    return kNoProfileScope;
  }
  const bool online = policy_ == ExclusiveCapturePolicy::kOnlineExclusiveSums;
  if ((online ? depth_ : record_count_) == capacity_) {
    overflowed_ = true;
    recording_error_ = ExclusiveLedgerError::kCapacityOverflow;
    return kNoProfileScope;
  }

  if (scope_count_ == std::numeric_limits<ProfileScopeId>::max()) {
    recording_error_ = ExclusiveLedgerError::kIntegerOverflow;
    return kNoProfileScope;
  }
  if (online && !ChargeOnline(begin_ns)) return kNoProfileScope;
  const ProfileScopeId scope_id = static_cast<ProfileScopeId>(++scope_count_);
  storage_[online ? depth_ : record_count_] = {scope_id,
                              active_scope_id_,
                              begin_ns,
                              0,
                              window_.logical_rank,
                              window_.control_thread_token,
                              category,
                              source_site};
  ++depth_;
  record_count_ = online ? std::max(record_count_, depth_) : record_count_ + 1;
  online_.maximum_nesting_depth = std::max(
      online_.maximum_nesting_depth, static_cast<std::uint64_t>(depth_));
  active_scope_id_ = scope_id;
  return scope_id;
}

void ExclusiveIntervalLedger::EndAt(ProfileScopeId scope_id,
                                    ProfileTimestampNs end_ns) noexcept {
  if (recording_error_ != ExclusiveLedgerError::kNone) return;
  if (!window_open_ || active_scope_id_ == kNoProfileScope) {
    recording_error_ = ExclusiveLedgerError::kMissingRoot;
    return;
  }
  if (thread_token_() != window_.control_thread_token) {
    recording_error_ = ExclusiveLedgerError::kWrongThread;
    return;
  }
  if (scope_id != active_scope_id_ || scope_id == 1) {
    recording_error_ = ExclusiveLedgerError::kMissingParent;
    return;
  }
  const bool online = policy_ == ExclusiveCapturePolicy::kOnlineExclusiveSums;
  ProfileIntervalRecord &record = storage_[online ? depth_ - 1 : scope_id - 1];
  record.end_ns = end_ns;
  if (end_ns <= record.begin_ns) {
    recording_error_ = ExclusiveLedgerError::kNegativeDuration;
    return;
  }
  if (online && !ChargeOnline(end_ns)) return;
  active_scope_id_ = record.parent_scope_id;
  --depth_;
}

void ExclusiveIntervalLedger::EndRankProcessWindowAt(
    ProfileTimestampNs end_ns) noexcept {
  if (recording_error_ != ExclusiveLedgerError::kNone) return;
  if (!window_open_ || active_scope_id_ != 1) {
    recording_error_ = ExclusiveLedgerError::kOpenScope;
    return;
  }
  if (thread_token_() != window_.control_thread_token) {
    recording_error_ = ExclusiveLedgerError::kWrongThread;
    return;
  }
  if (end_ns <= window_.begin_ns) {
    recording_error_ = ExclusiveLedgerError::kInvalidRankWindow;
    return;
  }

  if (policy_ == ExclusiveCapturePolicy::kOnlineExclusiveSums &&
      !ChargeOnline(end_ns)) return;
  storage_[0].end_ns = end_ns;
  window_.end_ns = end_ns;
  active_scope_id_ = kNoProfileScope;
  window_open_ = false;
  depth_ = 0;
}

bool ExclusiveIntervalLedger::ChargeOnline(ProfileTimestampNs timestamp) noexcept {
  if (timestamp < last_timestamp_) {
    recording_error_ = ExclusiveLedgerError::kCrossingIntervals;
    return false;
  }
  const auto elapsed = timestamp - last_timestamp_;
  auto &category = online_.category_ns[static_cast<std::size_t>(
      storage_[depth_ - 1].category)];
  const auto ancestors = static_cast<std::uint64_t>(depth_ - 1);
  if ((ancestors != 0 && elapsed > std::numeric_limits<std::uint64_t>::max() / ancestors) ||
      !CheckedAdd(category, elapsed, &category) ||
      !CheckedAdd(online_.covered_union_ns, elapsed, &online_.covered_union_ns) ||
      !CheckedAdd(online_.raw_nested_overlap_ns, elapsed * ancestors,
                  &online_.raw_nested_overlap_ns)) {
    recording_error_ = ExclusiveLedgerError::kIntegerOverflow;
    return false;
  }
  last_timestamp_ = timestamp;
  return true;
}

std::optional<ExclusiveLedgerAnalysis> ExclusiveIntervalLedger::OnlinePrefixAt(
    ProfileTimestampNs timestamp) const noexcept {
  if (policy_ != ExclusiveCapturePolicy::kOnlineExclusiveSums) return std::nullopt;
  auto result = online_;
  result.error = recording_error_;
  if (result.error == ExclusiveLedgerError::kNone &&
      thread_token_() != window_.control_thread_token)
    result.error = ExclusiveLedgerError::kWrongThread;
  if (result.error == ExclusiveLedgerError::kNone &&
      (!window_open_ || depth_ == 0))
    result.error = ExclusiveLedgerError::kInvalidRankWindow;
  if (result.error == ExclusiveLedgerError::kNone && timestamp < last_timestamp_)
    result.error = ExclusiveLedgerError::kNegativeDuration;
  if (result.error == ExclusiveLedgerError::kNone) {
    const auto elapsed = timestamp - last_timestamp_;
    const auto ancestors = static_cast<std::uint64_t>(depth_ - 1);
    auto& category = result.category_ns[static_cast<std::size_t>(
        storage_[depth_ - 1].category)];
    if ((ancestors != 0 && elapsed > std::numeric_limits<std::uint64_t>::max()/ancestors) ||
        !CheckedAdd(category, elapsed, &category) ||
        !CheckedAdd(result.covered_union_ns, elapsed, &result.covered_union_ns) ||
        !CheckedAdd(result.raw_nested_overlap_ns, elapsed*ancestors,
                    &result.raw_nested_overlap_ns))
      result.error = ExclusiveLedgerError::kIntegerOverflow;
  }
  result.valid = result.error == ExclusiveLedgerError::kNone;
  return result;
}

ExclusiveLedgerAnalysis ExclusiveIntervalLedger::Analyze() const {
  auto result = policy_ == ExclusiveCapturePolicy::kOnlineExclusiveSums
      ? online_ : AnalyzeExclusiveIntervals(window_, storage_, record_count_);
  if (recording_error_ != ExclusiveLedgerError::kNone) {
    result.valid = false;
    result.error = recording_error_;
  } else if (policy_ == ExclusiveCapturePolicy::kOnlineExclusiveSums) {
    result.error = window_open_ || window_.end_ns == 0
        ? ExclusiveLedgerError::kOpenScope : ExclusiveLedgerError::kNone;
    result.valid = result.error == ExclusiveLedgerError::kNone;
  }
  return result;
}

const RankProcessWindow &ExclusiveIntervalLedger::window() const noexcept {
  return window_;
}

const ProfileIntervalRecord *ExclusiveIntervalLedger::records() const noexcept {
  return storage_;
}

std::size_t ExclusiveIntervalLedger::capacity() const noexcept {
  return capacity_;
}

std::size_t ExclusiveIntervalLedger::record_count() const noexcept {
  return record_count_;
}

bool ExclusiveIntervalLedger::overflowed() const noexcept {
  return overflowed_;
}

ExclusiveLedgerError ExclusiveIntervalLedger::recording_error() const noexcept {
  return recording_error_;
}

ExclusiveLedgerAnalysis AnalyzeExclusiveIntervals(
    const RankProcessWindow &window, const ProfileIntervalRecord *records,
    std::size_t record_count) {
  ExclusiveLedgerAnalysis analysis;
  if (record_count > std::numeric_limits<std::size_t>::max() / 2) {
    return Invalid(analysis, ExclusiveLedgerError::kIntegerOverflow);
  }
  if (record_count > kMaxExclusiveIntervalCapacity) {
    return Invalid(analysis, ExclusiveLedgerError::kCapacityOverflow);
  }
  if (window.end_ns == 0) {
    return Invalid(analysis, ExclusiveLedgerError::kOpenScope);
  }
  if (records == nullptr || record_count == 0) {
    return Invalid(analysis, ExclusiveLedgerError::kMissingRoot);
  }
  const bool invalid_rank_window = window.end_ns <= window.begin_ns;

  ExclusiveLedgerError first_error = ExclusiveLedgerError::kNone;
  std::uint64_t total_duration_ns = 0;
  for (std::size_t index = 0; index < record_count; ++index) {
    const ProfileIntervalRecord &record = records[index];
    if (record.logical_rank != window.logical_rank &&
        first_error == ExclusiveLedgerError::kNone) {
      first_error = ExclusiveLedgerError::kWrongRank;
    }
    if (record.control_thread_token != window.control_thread_token &&
        first_error == ExclusiveLedgerError::kNone) {
      first_error = ExclusiveLedgerError::kWrongThread;
    }
    if (!IsKnownCategory(record.category) &&
        first_error == ExclusiveLedgerError::kNone) {
      first_error = ExclusiveLedgerError::kUnknownCategory;
    }
    if (!IsKnownSourceSite(record.source_site) &&
        first_error == ExclusiveLedgerError::kNone) {
      first_error = ExclusiveLedgerError::kUnknownSourceSite;
    }
    if (invalid_rank_window) continue;
    if (record.end_ns <= record.begin_ns &&
        first_error == ExclusiveLedgerError::kNone) {
      first_error = ExclusiveLedgerError::kNegativeDuration;
    }
    if (record.end_ns > record.begin_ns) {
      const ProfileTimestampNs left_end =
          std::min(record.end_ns, window.begin_ns);
      const ProfileTimestampNs right_begin =
          std::max(record.begin_ns, window.end_ns);
      std::uint64_t outside_ns = 0;
      if (record.begin_ns < window.begin_ns) {
        outside_ns = left_end - record.begin_ns;
      }
      if (record.end_ns > window.end_ns) {
        if (!CheckedAdd(outside_ns, record.end_ns - right_begin,
                        &outside_ns)) {
          if (first_error == ExclusiveLedgerError::kNone) {
            first_error = ExclusiveLedgerError::kIntegerOverflow;
          }
          continue;
        }
      }
      if (!CheckedAdd(analysis.out_of_window_ns, outside_ns,
                      &analysis.out_of_window_ns)) {
        if (first_error == ExclusiveLedgerError::kNone) {
          first_error = ExclusiveLedgerError::kIntegerOverflow;
        }
        continue;
      }
      if (outside_ns != 0 && first_error == ExclusiveLedgerError::kNone) {
        first_error = ExclusiveLedgerError::kOutOfWindow;
      }
      if (!CheckedAdd(total_duration_ns, record.end_ns - record.begin_ns,
                      &total_duration_ns)) {
        if (first_error == ExclusiveLedgerError::kNone) {
          first_error = ExclusiveLedgerError::kIntegerOverflow;
        }
      }
    }
  }
  if (first_error != ExclusiveLedgerError::kNone) {
    return Invalid(analysis, first_error);
  }
  if (invalid_rank_window) {
    return Invalid(analysis, ExclusiveLedgerError::kInvalidRankWindow);
  }

  const ProfileIntervalRecord &root = records[0];
  if (root.scope_id != 1 || root.parent_scope_id != kNoProfileScope ||
      root.begin_ns != window.begin_ns || root.end_ns != window.end_ns ||
      root.logical_rank != window.logical_rank ||
      root.control_thread_token != window.control_thread_token ||
      root.category != ExclusiveActivityCategory::kUnattributed ||
      root.source_site != ProfileSourceSite::kRankProcessRoot) {
    return Invalid(analysis, ExclusiveLedgerError::kMissingRoot);
  }

  std::vector<ScopeIndex> scope_indices;
  scope_indices.reserve(record_count);
  for (std::size_t index = 0; index < record_count; ++index) {
    scope_indices.push_back({records[index].scope_id, index});
  }
  std::sort(scope_indices.begin(), scope_indices.end(),
            [](const ScopeIndex &left, const ScopeIndex &right) {
              return left.scope_id < right.scope_id;
            });
  for (std::size_t index = 0; index < scope_indices.size(); ++index) {
    if (scope_indices[index].scope_id == kNoProfileScope ||
        (index != 0 && scope_indices[index - 1].scope_id ==
                           scope_indices[index].scope_id)) {
      return Invalid(analysis, ExclusiveLedgerError::kMissingParent);
    }
  }

  const std::size_t no_index = record_count;
  std::vector<std::size_t> parent_indices(record_count, no_index);
  parent_indices[0] = 0;
  for (std::size_t index = 1; index < record_count; ++index) {
    const ProfileIntervalRecord &record = records[index];
    if (record.parent_scope_id == kNoProfileScope) {
      return Invalid(analysis, ExclusiveLedgerError::kMissingParent);
    }
    const std::size_t parent_index =
        FindRecordIndex(scope_indices, record.parent_scope_id);
    if (parent_index == no_index) {
      return Invalid(analysis, ExclusiveLedgerError::kMissingParent);
    }
    const ProfileIntervalRecord &parent = records[parent_index];
    if (parent.begin_ns > record.begin_ns || parent.end_ns < record.end_ns) {
      return Invalid(analysis, ExclusiveLedgerError::kCrossingIntervals);
    }
    parent_indices[index] = parent_index;
  }

  std::vector<std::uint64_t> depths(record_count, 0);
  std::vector<unsigned char> states(record_count, 0);
  depths[0] = 1;
  states[0] = 2;
  for (std::size_t index = 1; index < record_count; ++index) {
    if (depths[index] != 0) continue;
    std::size_t current = index;
    std::uint64_t hops = 0;
    while (depths[current] == 0) {
      if (states[current] == 1) {
        return Invalid(analysis, ExclusiveLedgerError::kCrossingIntervals);
      }
      states[current] = 1;
      ++hops;
      current = parent_indices[current];
    }
    std::uint64_t depth = depths[current] + hops;
    current = index;
    while (hops != 0) {
      depths[current] = depth;
      states[current] = 2;
      current = parent_indices[current];
      --depth;
      --hops;
    }
  }

  std::vector<Boundary> boundaries;
  boundaries.reserve(record_count * 2);
  for (std::size_t index = 0; index < record_count; ++index) {
    boundaries.push_back({records[index].begin_ns, index, false});
    boundaries.push_back({records[index].end_ns, index, true});
  }
  std::sort(boundaries.begin(), boundaries.end(),
            [&records, &depths](const Boundary &left, const Boundary &right) {
              if (left.timestamp_ns != right.timestamp_ns) {
                return left.timestamp_ns < right.timestamp_ns;
              }
              if (left.is_end != right.is_end) return left.is_end;
              if (depths[left.record_index] != depths[right.record_index]) {
                return left.is_end
                           ? depths[left.record_index] > depths[right.record_index]
                           : depths[left.record_index] < depths[right.record_index];
              }
              if (left.is_end &&
                  records[left.record_index].begin_ns !=
                      records[right.record_index].begin_ns) {
                return records[left.record_index].begin_ns >
                       records[right.record_index].begin_ns;
              }
              if (!left.is_end &&
                  records[left.record_index].end_ns !=
                      records[right.record_index].end_ns) {
                return records[left.record_index].end_ns >
                       records[right.record_index].end_ns;
              }
              return records[left.record_index].scope_id <
                     records[right.record_index].scope_id;
            });

  std::vector<std::size_t> active_indices;
  active_indices.reserve(record_count);
  ProfileTimestampNs previous_timestamp_ns = window.begin_ns;
  for (const Boundary &boundary : boundaries) {
    if (boundary.timestamp_ns > previous_timestamp_ns) {
      const std::uint64_t segment_ns =
          boundary.timestamp_ns - previous_timestamp_ns;
      if (active_indices.empty()) {
        if (!CheckedAdd(analysis.gap_ns, segment_ns, &analysis.gap_ns)) {
          return Invalid(analysis, ExclusiveLedgerError::kIntegerOverflow);
        }
      } else {
        if (!CheckedAdd(analysis.covered_union_ns, segment_ns,
                        &analysis.covered_union_ns)) {
          return Invalid(analysis, ExclusiveLedgerError::kIntegerOverflow);
        }
        const std::size_t active_index = active_indices.back();
        const std::size_t category_index = static_cast<std::size_t>(
            records[active_index].category);
        if (!CheckedAdd(analysis.category_ns[category_index], segment_ns,
                        &analysis.category_ns[category_index])) {
          return Invalid(analysis, ExclusiveLedgerError::kIntegerOverflow);
        }
      }
      previous_timestamp_ns = boundary.timestamp_ns;
    }

    const ProfileIntervalRecord &record = records[boundary.record_index];
    if (boundary.is_end) {
      if (active_indices.empty() ||
          active_indices.back() != boundary.record_index) {
        return Invalid(analysis, ExclusiveLedgerError::kCrossingIntervals);
      }
      active_indices.pop_back();
      continue;
    }
    if (boundary.record_index == 0) {
      if (!active_indices.empty()) {
        return Invalid(analysis, ExclusiveLedgerError::kCrossingIntervals);
      }
    } else if (active_indices.empty() ||
               records[active_indices.back()].scope_id !=
                   record.parent_scope_id) {
      return Invalid(analysis, ExclusiveLedgerError::kCrossingIntervals);
    }
    active_indices.push_back(boundary.record_index);
    analysis.maximum_nesting_depth = std::max(
        analysis.maximum_nesting_depth,
        static_cast<std::uint64_t>(active_indices.size()));
  }
  if (!active_indices.empty()) {
    return Invalid(analysis, ExclusiveLedgerError::kOpenScope);
  }
  if (previous_timestamp_ns != window.end_ns) {
    return Invalid(analysis, ExclusiveLedgerError::kOutOfWindow);
  }
  if (analysis.covered_union_ns > total_duration_ns) {
    return Invalid(analysis, ExclusiveLedgerError::kIntegerOverflow);
  }
  analysis.raw_nested_overlap_ns = total_duration_ns - analysis.covered_union_ns;
  analysis.valid = true;
  return analysis;
}

}  // namespace sam::benchmark
