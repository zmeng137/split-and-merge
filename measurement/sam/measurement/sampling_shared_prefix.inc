// Called only with dense ids built from complete, broadcast sampled histories.
// Compute/transfer each selected history once; expand on the next owner.
BatchedBlockPrefixes DistributedTransfer::AdvanceSharedSamplePrefixes(
    std::size_t block,std::size_t batch,const std::vector<std::size_t>& physical,
    const std::vector<sam::Complex>& prefixes,std::size_t threads,
    const std::vector<double>& masses,const std::vector<std::size_t>& histories) const {
  const auto& shape=impl_->blocks.at(block);
  const auto rank=impl_->transport.logical_rank();
  std::vector<std::size_t> representatives,selected;
  std::vector<double> selected_masses;
  std::vector<sam::Complex> compact;
  impl_->RunAgreedLocal([&]{
    if(!batch||physical.size()!=batch||masses.size()!=batch||histories.size()!=batch)
      throw local::LocalInputError("shared sampling prefix metadata shape differs");
    representatives.assign(batch,batch);
    std::size_t rows=0;
    for(std::size_t shot=0;shot<batch;++shot){
      const auto row=histories[shot];
      if(row>=batch)throw local::LocalInputError("sampled history outside batch");
      rows=std::max(rows,row+1);
      if(representatives[row]==batch)representatives[row]=shot;
      else if(physical[shot]!=physical[representatives[row]]||masses[shot]!=masses[representatives[row]])
        throw local::InternalFault("identical sampled histories have different selections");
    }
    representatives.resize(rows);
    for(auto shot:representatives)if(shot==batch)
      throw local::LocalInputError("sampled history ids are not dense");
  });
  if(representatives.size()==batch)
    return AdvanceBlockPrefixesImpl(block,batch,physical,prefixes,threads,true,&masses);
  impl_->RunAgreedLocal([&]{
    selected.reserve(representatives.size());selected_masses.reserve(representatives.size());
    if(rank==shape.owner_rank){
      if(prefixes.size()!=local::CheckedMultiply({batch,shape.chi_left}))
        throw local::LocalInputError("shared sampling prefix shape differs");
      compact.resize(local::CheckedMultiply({representatives.size(),shape.chi_left}));
    }
    for(std::size_t row=0;row<representatives.size();++row){
      const auto shot=representatives[row];selected.push_back(physical[shot]);selected_masses.push_back(masses[shot]);
      if(rank==shape.owner_rank)std::copy_n(prefixes.data()+shot*shape.chi_left,shape.chi_left,compact.data()+row*shape.chi_left);
    }
  });
  auto result=AdvanceBlockPrefixesImpl(block,representatives.size(),selected,compact,threads,true,&selected_masses);
  std::vector<sam::Complex>().swap(compact);
  impl_->RunAgreedLocal([&]{
    const auto target=block+1<impl_->blocks.size()?impl_->blocks[block+1].owner_rank:shape.owner_rank;
    if(rank==target){
      std::vector<sam::Complex> expanded(local::CheckedMultiply({batch,shape.chi_right}));
      for(std::size_t shot=0;shot<batch;++shot)
        std::copy_n(result.values.data()+histories[shot]*shape.chi_right,shape.chi_right,expanded.data()+shot*shape.chi_right);
      result.values=std::move(expanded);
    }
    result.batch_size=batch;
  });
  return result;
}
