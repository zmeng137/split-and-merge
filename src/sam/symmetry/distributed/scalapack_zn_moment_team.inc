// Private MPI primitives. Called at existing batch/column boundaries.
void DistributeTeamPanel(MPI_Comm local_team,Complex* values,S elements){
  // Stream route admission bounds the packed panel by INT_MAX/sizeof(Entry).
  Require(elements<=static_cast<S>(std::numeric_limits<int>::max()/2),"Zn team panel exceeds MPI count");
  Mpi(MPI_Bcast(reinterpret_cast<double*>(values),static_cast<int>(2*elements),MPI_DOUBLE,0,local_team));
}

int AssembleTeamEnvironment(MPI_Comm local_team,S lane,S lanes,const std::vector<S>& dimensions,
    const std::array<S,max_charges>& stripe_offsets,const std::array<S,max_charges>& full_offsets,
    const Complex* stripe,Complex* full,int* counts,int* displacements){
  int status=MPI_SUCCESS;
  // All products are bounded by the pre-admitted full output (<=INT_MAX/2).
  // Defer MPI error propagation until every lane has issued the same sequence.
  for(S q=0;q<dimensions.size();++q){const S r=dimensions[q];if(!r)continue;
    for(S i=0;i<lanes;++i){
      const S first=zn_moment_team::Column(i,r,lanes),last=zn_moment_team::Column(i+1,r,lanes);
      counts[i]=static_cast<int>(2*r*(last-first));displacements[i]=static_cast<int>(2*r*first);
    }
    const S width=zn_moment_team::Column(lane+1,r,lanes)-zn_moment_team::Column(lane,r,lanes);
    for(S channel=0;channel<3;++channel){
      const int next=MPI_Allgatherv(reinterpret_cast<const double*>(stripe+stripe_offsets[q]+channel*r*width),
          static_cast<int>(2*r*width),MPI_DOUBLE,reinterpret_cast<double*>(full+full_offsets[q]+channel*r*r),
          counts,displacements,MPI_DOUBLE,local_team);
      if(next!=MPI_SUCCESS)status=next;
    }
  }
  return status;
}
