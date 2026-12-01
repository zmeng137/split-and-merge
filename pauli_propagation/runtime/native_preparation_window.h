#pragma once
#include "native_operator_evolution.h"
#include "contracts/sha256.h"

namespace sam::mpo_measurement::inverse {
// Independently received from the authenticated compiler index; never from either wire buffer.
struct WindowPins {
  S source_operation{},source_step{},target_step{},sites{},depth{},gates{},entries{},page_bytes{},table_bytes{};
  std::string query;
  Sha256Digest owner{},logical{},program{},physical{},prefix{},seed{},compression{},generation{},page_sha{},table_sha{};
};
// Call before loading either raw file. Hold this resident lease through the evolution.
S PreparationDecodeBytes(const WindowPins&);
OperatorWindow DecodePreparationWindow(const WindowPins&,std::string_view page,std::string_view table,S admitted_bytes);
}
