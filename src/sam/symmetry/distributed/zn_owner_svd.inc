// Included in the Zn factorization adapter's private namespace.
// Disjoint ranks each own at most one complete charge matrix in a batch.
// LAPACK returns its complete spectrum and economy vectors. Only the prefix
// needed by the existing global-chi selection travels back to the parent.
using ComplexEntry = ScalapackComplex128;

bool SelectiveShape(const NativeGemmMatrixView& input, S keep) {
  const S k = std::min(input.shape[0],input.shape[1]);
  return k >= 128 && keep > 0 && keep <= k/4;
}

NativeSvdResult SolveOwnerSector(const ScalapackNativeGemm& owner,
                                 const NativeGemmMatrixView& input, S keep,
                                 S workspace_limit, bool selective, const char*& route) {
  route = "policy";
  if (selective && SelectiveShape(input,keep)) {
    const int m = static_cast<int>(input.shape[0]), n = static_cast<int>(input.shape[1]);
    const S k = std::min(m,n);
    const auto size = selective_lapack::Query(m,n,static_cast<int>(keep));
    const S bytes = Sum(Product(size.complex_count,sizeof(ComplexEntry)),
                        Sum(Product(size.real_count,sizeof(double)),Product(size.integer_count,sizeof(int))));
    const char* retry = "workspace-query";
    if (size.lapack_length && bytes<=workspace_limit) {
      auto safety = owner.ledger()->ReserveWorkspace(owner.safety_reserve_bytes());
      auto lease = owner.ledger()->ReserveWorkspace(bytes);
      std::unique_ptr<ComplexEntry[]> complex(new ComplexEntry[size.complex_count]);
      std::unique_ptr<double[]> real(new double[size.real_count]);
      std::unique_ptr<int[]> integers(new int[size.integer_count]);
      NativeSvdResult result;
      result.spectrum_lease = std::make_shared<local::MemoryReservation>(
          owner.ledger()->ReserveResident(Product(k,sizeof(double))));
      result.singular_values.resize(k);
      Require(result.singular_values.capacity()==k,"Zn selective spectrum exceeds admission");
      result.u = AllocateNativeSvdMatrix(owner,{input.shape[0],keep},input.tile);
      result.vh = AllocateNativeSvdMatrix(owner,{keep,input.shape[1]},input.tile);
      Require(result.u.leading_dimension==input.shape[0] && result.vh.leading_dimension==keep,
              "Zn selective factors need compact singleton columns");
      {
        benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeSvd);
        retry = selective_lapack::Solve(m,n,static_cast<int>(keep),input.data,
            static_cast<int>(input.leading_dimension),result.singular_values.data(),result.u.data,
            result.vh.data,size,complex.get(),real.get(),integers.get());
      }
      if (!retry) {
        route = nullptr;
        return result;
      }
    }
    route = retry;
  }
  return FactorizeNativeSingletonLapack(owner,input,keep,workspace_limit);
}

bool OwnerSvdEligible(const ScalapackNativeGemm& parent,
                      const std::vector<NativeGemmMatrixView>& inputs, S workspace_limit) {
  int eligible = 1;
  // Validation and metadata agreement precede this call. Keep even a local
  // layout/admission exception collective before ranks choose their solver.
  Phase(parent.borrowed_communicator(), [&] {
    for (const auto& input : inputs) {
      if (Empty(input)) continue;
      if (!selective_lapack::SupportedShape(input.shape[0],input.shape[1]) ||
          input.shape != input.global_shape) {
        eligible = 0;
        break;
      }
      const auto layout = parent.LocalLayout(input.shape, input.tile);
      // Direct Gatherv sends each logical shard contiguously without LD padding.
      // Allow a conservative 128 bytes per global matrix element for the local
      // route, including the bounded rectangular case. This is only a routing
      // prefilter: ZGESDD's workspace query and the ledger still admit real storage.
      if (input.leading_dimension != layout.leading_dimension ||
          Product(input.shape[0], input.shape[1]) > workspace_limit / 128) {
        eligible = 0;
        break;
      }
    }
  });
  int all_eligible = 0;
  Mpi(MPI_Allreduce(&eligible, &all_eligible, 1, MPI_INT, MPI_MIN,
                    parent.borrowed_communicator()));
  return all_eligible != 0;
}

void TransferOwnerSector(const ScalapackNativeGemm& parent, S owner,
                         const NativeGemmMatrixView& distributed,
                         const NativeGemmMatrixView& singleton, bool gather,
                         S workspace_limit, NativeSvdStatistics& statistics) {
  const auto comm = parent.borrowed_communicator();
  const auto ranks = parent.logical_size();
  const auto rank = parent.logical_rank();
  const auto shape = distributed.shape;
  const auto tile = distributed.tile;
  const bool is_owner = rank == owner;
  const double started = MPI_Wtime();
  std::optional<local::MemoryReservation> route_lease;
  std::vector<ScalapackLocalMatrixLayout> layouts;
  std::vector<int> counts, displacements;
  std::unique_ptr<ComplexEntry[]> packed;
  Phase(comm, [&] {
    const S elements = Product(shape[0], shape[1]);
    const S payload_bytes = Product(elements, sizeof(ComplexEntry));
    const S metadata_bytes = Product(ranks, sizeof(ScalapackLocalMatrixLayout) + 2 * sizeof(int));
    const S route_bytes = Sum(metadata_bytes, is_owner ? payload_bytes : 0);
    Require(route_bytes <= workspace_limit &&
            payload_bytes <= static_cast<S>(std::numeric_limits<int>::max()),
            "Zn owner redistribution exceeds workspace or MPI count limit");
    route_lease.emplace(parent.ledger()->ReserveWorkspace(route_bytes));
    layouts = BuildScalapackLocalMatrixLayouts(shape, parent.grid(), {tile,tile},
                                               parent.rank_order());
    counts.resize(ranks);
    displacements.resize(ranks);
    Require(layouts.capacity() == ranks && counts.capacity() == ranks &&
            displacements.capacity() == ranks, "Zn owner route metadata exceeds reservation");
    S offset = 0;
    for (S member = 0; member < ranks; ++member) {
      displacements[member] = static_cast<int>(offset);
      counts[member] = static_cast<int>(Product(layouts[member].local_elements,
                                                sizeof(ComplexEntry)));
      offset = Sum(offset, static_cast<S>(counts[member]));
    }
    Require(offset == payload_bytes, "Zn owner redistribution does not cover the matrix");
    if (is_owner) {
      Require(singleton.shape == shape && singleton.data &&
              singleton.leading_dimension >= shape[0], "Zn owner buffer shape differs");
      packed.reset(new ComplexEntry[elements]);
    }
  });
  // Pack/unpack column spans. Each contiguous span ends at a block-cyclic
  // row-tile boundary, even for a partial last tile and a permuted rank map.
  const auto reorder = [&] {
    for (S member = 0; member < ranks; ++member) {
      const auto& layout = layouts[member];
      auto* shard = packed.get() + static_cast<S>(displacements[member]) / sizeof(ComplexEntry);
      for (S j = 0; j < layout.local_columns; ++j) {
        const S col = (j / tile * parent.grid()[1] + layout.process_column) * tile + j % tile;
        for (S i = 0; i < layout.local_rows; i += tile) {
          const S row = (i / tile * parent.grid()[0] + layout.process_row) * tile;
          const S length = std::min(tile, layout.local_rows - i);
          auto* column_span = singleton.data + col * singleton.leading_dimension + row;
          auto* shard_span = shard + j * layout.local_rows + i;
          if (gather) std::copy_n(shard_span, length, column_span);
          else std::copy_n(column_span, length, shard_span);
        }
      }
    }
  };
  ComplexEntry dummy{};
  auto* local_data = distributed.data ? distributed.data : &dummy;
  auto* packet = packed ? packed.get() : &dummy;
  if (gather) {
    Mpi(MPI_Gatherv(local_data, counts[rank], MPI_BYTE, packet, counts.data(),
                    displacements.data(), MPI_BYTE, static_cast<int>(owner), comm));
    if (is_owner) reorder();
  } else {
    if (is_owner) reorder();
    Mpi(MPI_Scatterv(packet, counts.data(), displacements.data(), MPI_BYTE,
                     local_data, counts[rank], MPI_BYTE, static_cast<int>(owner), comm));
  }
  const S remote = is_owner ? Product(shape[0], shape[1]) - layouts[rank].local_elements
                            : layouts[rank].local_elements;
  // Logical nonlocal payload, excluding MPI implementation traffic.
  if (gather != is_owner) {
    statistics.core_sent_values += remote;
    statistics.core_wire_bytes += remote * sizeof(ComplexEntry);
  } else {
    statistics.core_received_values += remote;
    statistics.core_received_wire_bytes += remote * sizeof(ComplexEntry);
  }
  ++statistics.core_route_calls;
  ++statistics.core_route_frames;
  statistics.core_route_nanoseconds += static_cast<U>((MPI_Wtime() - started) * 1e9);
}

void FactorizeOnSectorOwners(const ScalapackNativeGemm& parent,
                             const std::vector<NativeGemmMatrixView>& inputs,
                             S maximum_vectors, S workspace_limit, bool selective,
                             std::vector<NativeSvdResult>& factors,
                             std::vector<NativeZnSectorSvdResult>& sectors,
                             S split_number, bool global_retry) {
  const auto comm = parent.borrowed_communicator();
  const S ranks = parent.logical_size(), rank = parent.logical_rank();
  std::optional<ScalapackNativeGemm> singleton;
  Phase(comm, [&] {
    if (rank < inputs.size()) {
      auto assembly = BuildScalapackNativeGemmForAssembly(
          MPI_COMM_SELF, {1,1}, {0}, parent.ledger(), parent.safety_reserve_bytes());
      singleton.emplace(assembly.TakeBackend());
    }
  });
  for (S first = 0; first < inputs.size(); first += ranks) {
    const S count = std::min(ranks, inputs.size() - first);
    NativeGemmMatrixView local_input;
    NativeSvdResult local_result;
    U owner_nanoseconds = 0;
    for (S member = 0; member < count; ++member) {
      const S q = first + member;
      const auto& input = inputs[q];
      if (Empty(input)) continue;
      Phase(comm, [&] {
        if (rank == member) {
          local_input = AllocateNativeSvdMatrix(*singleton, input.shape, input.tile);
        }
      });
      TransferOwnerSector(parent, member, input, local_input, true, workspace_limit,
                          sectors[q].statistics);
    }
    // The only communicator touched by each solver in this phase is MPI_SELF.
    // Parent-wide error agreement follows the concurrent, independent solves.
    Phase(comm, [&] {
      if (rank < count && !Empty(local_input)) {
        const double start = MPI_Wtime();
        const char* route = nullptr;
        local_result = SolveOwnerSector(*singleton,local_input,maximum_vectors,workspace_limit,selective,route);
        owner_nanoseconds = static_cast<U>((MPI_Wtime() - start) * 1e9);
        if (split_number) {
          std::fprintf(stderr,"{\"schema\":\"sam.zn_selective_sector.v1\",\"split_ordinal\":%zu,"
              "\"owner_rank\":%zu,\"charge\":%zu,\"m\":%zu,\"n\":%zu,\"phase\":\"%s\","
              "\"solver\":\"%s\",\"reason\":\"%s\"}\n",split_number,rank,first+rank,
              local_input.shape[0],local_input.shape[1],global_retry?"global-cut-retry":"initial",
              route?"zgesdd":"selective",global_retry?"unresolved-global-cut":(route?route:"accepted"));
        }
        local_input = {};
      }
    });
    for (S member = 0; member < count; ++member) {
      const S q = first + member;
      const auto& input = inputs[q];
      if (Empty(input)) continue;
      auto& result = factors[q];
      auto& stats = sectors[q].statistics;
      const S m = input.shape[0], n = input.shape[1], k = std::min(m,n);
      const S keep = std::min(k,maximum_vectors);
      Phase(comm, [&] {
        result.u = AllocateNativeSvdMatrix(parent, {m,keep}, input.tile);
        result.vh = AllocateNativeSvdMatrix(parent, {keep,n}, input.tile);
        if (rank == member) {
          result.spectrum_lease = std::move(local_result.spectrum_lease);
          result.singular_values = std::move(local_result.singular_values);
        } else {
          result.spectrum_lease = std::make_shared<local::MemoryReservation>(
              parent.ledger()->ReserveResident(Product(k,sizeof(double))));
          result.singular_values.resize(k);
        }
        Require(result.singular_values.size() == k && result.singular_values.capacity() == k,
                "Zn owner spectrum allocation differs from admission");
      });
      TransferOwnerSector(parent, member, result.u, local_result.u, false, workspace_limit, stats);
      TransferOwnerSector(parent, member, result.vh, local_result.vh, false, workspace_limit, stats);
      Mpi(MPI_Bcast(result.singular_values.data(), static_cast<int>(k), MPI_DOUBLE,
                    static_cast<int>(member), comm));
      stats.actual_core_m = stats.actual_factor_m = m;
      stats.actual_core_n = stats.actual_factor_n = n;
      stats.actual_core_ranks = stats.actual_core_grid_rows = stats.actual_core_grid_columns = 1;
      stats.actual_core_tile = input.tile;
      // Each rank records its own compute interval, with zero for nonowners.
      // Adding durations across sectors/ranks is owner CPU-side time, not wall.
      if (rank == member) stats.core_svd_nanoseconds += owner_nanoseconds;
    }
  }
}
