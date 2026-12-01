#ifndef SAM_PAULI_NATIVE_CORE_COMPAT_H_
#define SAM_PAULI_NATIVE_CORE_COMPAT_H_
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace sam::mpo_measurement::core_compat {
template<class T,class=void>struct HasZzWorkspace:std::false_type{};
template<class T>struct HasZzWorkspace<T,std::void_t<decltype(std::declval<T&>().gate.zz_route_workspace_bytes)>>:std::true_type{};
template<class T,class=void>struct HasLayoutHandoff:std::false_type{};
template<class T>struct HasLayoutHandoff<T,std::void_t<decltype(std::declval<T&>().layout_handoff)>>:std::true_type{};

// Mainline remains authoritative. Never silently ignore an explicitly requested
// capability that the selected core does not implement.
template<class T>void ForwardRoutePolicy(T& options,std::size_t workspace,bool handoff){
  if constexpr(!HasZzWorkspace<T>::value){
    if(workspace)throw std::invalid_argument("selected SAM core has no explicit ZZ route workspace option");
  }
  if constexpr(!HasLayoutHandoff<T>::value){
    if(handoff)throw std::invalid_argument("selected SAM core has no forward layout handoff option");
  }
  if constexpr(HasZzWorkspace<T>::value)options.gate.zz_route_workspace_bytes=workspace;
  if constexpr(HasLayoutHandoff<T>::value)options.layout_handoff=handoff;
}

struct GateRouteDetails {
  double mapping=0,packing=0,communication=0;
  std::size_t counts=0,payloads=0;
};
template<class T,class=void>struct HasGateDetails:std::false_type{};
template<class T>struct HasGateDetails<T,std::void_t<
    decltype(std::declval<const T&>().gate_route_mapping_seconds),
    decltype(std::declval<const T&>().gate_route_packing_seconds),
    decltype(std::declval<const T&>().gate_route_communication_seconds),
    decltype(std::declval<const T&>().gate_route_counts_calls),
    decltype(std::declval<const T&>().gate_route_payload_calls)>>:std::true_type{};
template<class T>std::optional<GateRouteDetails> GateDetails(const T& record){
  if constexpr(HasGateDetails<T>::value){
    return GateRouteDetails{record.gate_route_mapping_seconds,record.gate_route_packing_seconds,
      record.gate_route_communication_seconds,record.gate_route_counts_calls,record.gate_route_payload_calls};
  }else{
    return std::nullopt;
  }
}
}
#endif
