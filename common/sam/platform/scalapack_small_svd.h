#ifndef SAM_PLATFORM_SCALAPACK_SMALL_SVD_H_
#define SAM_PLATFORM_SCALAPACK_SMALL_SVD_H_

#include "platform/scalapack_lp64_abi.h"
#include "benchmark/factor_stage_profile.h"
#include "benchmark/profiled_external_call.h"
#include "benchmark/performance_profile.h"
#include "local/memory_budget.h"
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>

namespace sam::platform {

/** PZGESVD's internal 1-D grids must not have ranks with neither U nor VT.
 * Those ranks call the value-only LAPACK algorithm, whose last-bit rounding
 * can differ from the vector algorithm and trigger INFO=min(m,n)+1.
 * Affected cores have fewer than world_ranks squared entries. Redistribute
 * only those cores to rank zero, keeping the original input/output layouts.
 */
inline bool NeedsSmallScalapackSvd(int rows, int columns, int ranks) {
  return rows > 0 && columns > 0 && std::max(rows,columns) < ranks;
}

/** Own a 1x1 BLACS context belonging to rank zero of the parent communicator.
 * All parent ranks construct/destroy it in the same order. QueryBytes includes
 * all extra dense factors and exact queried workspace, before allocation.
 */
class SmallScalapackSvd final {
 public:
  SmallScalapackSvd(MPI_Comm comm, int rows, int columns,
      benchmark::PerformanceProfileRecorder* profile=nullptr) : m_(rows), n_(columns), k_(std::min(rows,columns)),profile_(profile) {
    try {
    Call(benchmark::NativeMpiOperation::kCommDup,[&]{return MPI_Comm_dup(comm,&comm_);});
    Call(benchmark::NativeMpiOperation::kCommRank,[&]{return MPI_Comm_rank(comm_,&rank_);});
    int ranks=0;Call(benchmark::NativeMpiOperation::kCommSize,[&]{return MPI_Comm_size(comm_,&ranks);});
    if(!NeedsSmallScalapackSvd(m_,n_,ranks)) throw std::invalid_argument("small SVD requires a bounded core");
    handle_=Csys2blacs_handle(comm_); context_=handle_;
    Cblacs_gridinit(&context_,"R",1,1);
      Prepare([&]{
        if(rank_!=0) return;
        Describe(&a_,m_,n_);Describe(&u_,m_,k_);Describe(&v_,k_,n_);
        ScalapackComplex128 dummy{},query{};double singular=0;
        // Workspace query writes only RWORK(1), per the ScaLAPACK contract.
        double real_query=0;int minus_one=-1,info=0;
        benchmark::ScopedPerformanceRegion query_region(profile_,benchmark::PerformanceRegion::kPzgesvdWorkspaceQuery);
        pzgesvd_("V","V",&m_,&n_,&dummy,&one_,&one_,a_.data(),&singular,
            &dummy,&one_,&one_,u_.data(),&dummy,&one_,&one_,v_.data(),
            &query,&minus_one,&real_query,&info);
        if(info!=0||!Workspace(query.real)||!Workspace(real_query))
          throw std::runtime_error("small SVD workspace query failed");
        workspace_={static_cast<int>(query.real),static_cast<int>(real_query)};
      });
      Call(benchmark::NativeMpiOperation::kBcast,[&]{return MPI_Bcast(workspace_.data(),2,MPI_INT,0,comm_);});
    } catch(...) { Release();throw; }
  }
  ~SmallScalapackSvd(){Release();}
  SmallScalapackSvd(const SmallScalapackSvd&)=delete;
  SmallScalapackSvd& operator=(const SmallScalapackSvd&)=delete;

  std::size_t QueryBytes() const {
    // Include a full extra factor set as a conservative redistribution reserve.
    const auto factors=local::CheckedAdd({
        local::CheckedMultiply({static_cast<std::size_t>(m_),static_cast<std::size_t>(n_)}),
        local::CheckedMultiply({static_cast<std::size_t>(m_),static_cast<std::size_t>(k_)}),
        local::CheckedMultiply({static_cast<std::size_t>(k_),static_cast<std::size_t>(n_)})});
    const auto elements=local::CheckedAdd({local::CheckedMultiply({2,factors}),static_cast<std::size_t>(workspace_[0])});
    return local::CheckedAdd({local::CheckedMultiply({elements,16}),
        local::CheckedMultiply({static_cast<std::size_t>(workspace_[1]),8})});
  }

  /** Buffer implements Allocate(role,count,allocator), data(), Release(). */
  template<template<class> class Buffer, class Allocator>
  void Execute(int parent_context, ScalapackComplex128* matrix,const int* matrix_desc,
      double* singular,ScalapackComplex128* u,const int* u_desc,
      ScalapackComplex128* vt,const int* vt_desc,const Allocator& allocator) {
    Buffer<ScalapackComplex128> a, left, right, work;
    Buffer<double> real_work;
    Prepare([&]{
      if(rank_!=0) return;
      a.Allocate("small-svd-input",static_cast<std::size_t>(m_)*n_,allocator);
      left.Allocate("small-svd-u",static_cast<std::size_t>(m_)*k_,allocator);
      right.Allocate("small-svd-vt",static_cast<std::size_t>(k_)*n_,allocator);
      work.Allocate("small-svd-work",workspace_[0],allocator);
      real_work.Allocate("small-svd-rwork",workspace_[1],allocator);
      if(allocator) allocator->validate_placement(allocator->context);
    });
    ScalapackComplex128 unused{};
    auto data=[&](auto& buffer){return rank_==0?buffer.data():&unused;};
    {
      benchmark::ScopedPerformanceRegion transfer(profile_,benchmark::PerformanceRegion::kRedistributionPayload);
      pzgemr2d_(&m_,&n_,matrix,&one_,&one_,matrix_desc,data(a),&one_,&one_,a_.data(),&parent_context);
    }
    // Only the 1x1 core owner executes PZGESVD. Keep its phase alive through
    // Prepare's existing status agreement, so failure cannot publish success.
    std::optional<benchmark::ScopedFactorStage> svd_stage;
    Prepare([&]{
      if(rank_!=0) return;
      int info=0;
      const auto begin=profile_?profile_->Now():0;
      svd_stage.emplace(benchmark::FactorStage::kNativeSvd,true,
          benchmark::FactorStageExecution{true,
              {static_cast<std::size_t>(m_),static_cast<std::size_t>(n_)},
              {1,1},{1,1},1,"PZGESVD"});
      {
      benchmark::ScopedPerformanceRegion factorization(profile_,benchmark::PerformanceRegion::kPzgesvdFactorization);
      pzgesvd_("V","V",&m_,&n_,a.data(),&one_,&one_,a_.data(),singular,
          left.data(),&one_,&one_,u_.data(),right.data(),&one_,&one_,v_.data(),
          work.data(),&workspace_[0],real_work.data(),&info);
      }
      if(profile_)profile_->RecordKernel({benchmark::KernelKind::kPzgesvd,
          static_cast<std::size_t>(m_),static_cast<std::size_t>(n_),{1,1},{1,1},begin,profile_->Now()});
      const auto failure="small SVD factorization failed: INFO="+std::to_string(info);
      if(info<0) throw local::InternalFault(failure);
      if(info>0) throw local::NumericalFailure(failure);
    });
    svd_stage.reset();
    Call(benchmark::NativeMpiOperation::kBcast,[&]{return MPI_Bcast(singular,k_,MPI_DOUBLE,0,comm_);});
    benchmark::ScopedPerformanceRegion transfer(profile_,benchmark::PerformanceRegion::kRedistributionPayload);
    pzgemr2d_(&m_,&k_,data(left),&one_,&one_,u_.data(),u,&one_,&one_,u_desc,&parent_context);
    pzgemr2d_(&k_,&n_,data(right),&one_,&one_,v_.data(),vt,&one_,&one_,vt_desc,&parent_context);
  }

 private:
  static void Check(int status){if(status!=MPI_SUCCESS)throw std::runtime_error("small SVD MPI failure");}
  template<class F> static void Call(benchmark::NativeMpiOperation op,F fn){
    Check(benchmark::InvokeActiveSamMpiCall(op,benchmark::ProfileSourceSite::kScalapackSvdProvider,fn));
  }
  template<class F> void Prepare(F fn){
    int status=0,all=0;
    std::array<char,256> reason{};
    auto remember=[&](const std::exception& e){std::snprintf(reason.data(),reason.size(),"%s",e.what());};
    try{fn();}
    catch(const local::ResourceLimit& e){status=1;remember(e);}
    catch(const std::bad_alloc& e){status=1;remember(e);}
    catch(const local::LocalInputError& e){status=2;remember(e);}
    catch(const std::invalid_argument& e){status=2;remember(e);}
    catch(const local::NumericalFailure& e){status=3;remember(e);}
    catch(const std::exception& e){status=4;remember(e);}
    catch(...){status=4;}
    Call(benchmark::NativeMpiOperation::kAllreduce,[&]{return MPI_Allreduce(&status,&all,1,MPI_INT,MPI_MAX,comm_);});
    if(!all)return;
    // Failure-only diagnostics retain native INFO without adding success-path
    // communication or allocating an error buffer on a memory-failing rank.
    int source=status==all?rank_:std::numeric_limits<int>::max(),first=0;
    Call(benchmark::NativeMpiOperation::kAllreduce,[&]{return MPI_Allreduce(&source,&first,1,MPI_INT,MPI_MIN,comm_);});
    Call(benchmark::NativeMpiOperation::kBcast,[&]{return MPI_Bcast(reason.data(),static_cast<int>(reason.size()),MPI_CHAR,first,comm_);});
    const auto failure=std::string("small SVD collective preparation failed: ")+reason.data();
    if(all==1)throw local::ResourceLimit(failure);
    if(all==2)throw local::LocalInputError(failure);
    if(all==3)throw local::NumericalFailure(failure);
    throw local::InternalFault(failure);
  }
  static bool Workspace(double value){return std::isfinite(value)&&value>=1&&std::trunc(value)==value&&value<=std::numeric_limits<int>::max();}
  void Describe(std::array<int,9>* desc,int rows,int columns){
    int info=0,zero=0;
    descinit_(desc->data(),&rows,&columns,&one_,&one_,&zero,&zero,&context_,&rows,&info);
    if(info!=0)throw std::runtime_error("small SVD descriptor failed");
  }
  void Release() noexcept {
    if(context_>=0)Cblacs_gridexit(context_);
    if(handle_>=0)Cfree_blacs_system_handle(handle_);
    context_=handle_=-1;
    if(comm_!=MPI_COMM_NULL)benchmark::InvokeActiveSamMpiCall(
        benchmark::NativeMpiOperation::kCommFree,benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept{return MPI_Comm_free(&comm_);});
  }
  MPI_Comm comm_=MPI_COMM_NULL;
  int m_,n_,k_,rank_=0,handle_=-1,context_=-1;
  const int one_=1;
  std::array<int,2> workspace_{};
  // CTXT=-1 denotes a rank outside the destination/source subgrid.
  std::array<int,9> a_{1,-1,0,0,1,1,0,0,1},u_=a_,v_=a_;
  benchmark::PerformanceProfileRecorder* profile_;
};
}  // namespace sam::platform
#endif
