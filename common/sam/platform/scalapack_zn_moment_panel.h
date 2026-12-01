#ifndef SAM_PLATFORM_SCALAPACK_ZN_MOMENT_PANEL_H_
#define SAM_PLATFORM_SCALAPACK_ZN_MOMENT_PANEL_H_

#include <algorithm>
#include <cstddef>

namespace sam::platform::zn_moment_panel {

// Block-cyclic ownership in [0, end). Inputs have been validated by the
// native matrix layout. The result never exceeds end.
inline std::size_t OwnedPrefix(std::size_t end, std::size_t tile,
                               std::size_t processes, std::size_t coordinate) {
  const auto blocks = end / tile;
  const auto extra = blocks % processes;
  return (blocks / processes + (coordinate < extra)) * tile +
         (coordinate == extra ? end % tile : 0);
}

// Any contiguous interval of length count is a number of full ownership
// periods and a remainder that covers at most one tile's owned elements.
inline std::size_t OwnedWindowBound(std::size_t count, std::size_t tile,
                                    std::size_t processes) {
  const auto blocks = count / tile;
  return blocks / processes * tile + (blocks % processes ? tile : count % tile);
}

inline std::size_t Global(std::size_t local, std::size_t tile,
                          std::size_t processes, std::size_t coordinate) {
  return (local / tile * processes + coordinate) * tile + local % tile;
}

inline long double EstimatedWork(std::size_t left,std::size_t right){
  return 3.L*left*right*(static_cast<long double>(left)+right);
}

struct WorkSegment {
  std::size_t first_term,terms,block,physical_first;
  long double work;
};
struct Placement { std::size_t worker,slot; };
struct LocalTerm { std::size_t block,physical; };
struct Worker {
  std::size_t rank,tie,used;
  long double batch_work,site_work;
};
struct BatchWork {
  std::size_t local_terms=0;
  long double maximum=0,total=0;
};

// Caller admits all arrays before use. Segments partition the batch's term
// indices. slots >= ceil(terms/ranks) guarantees a worker for each term.
// Longest terms go first. Batch work drives the barrier's makespan, with site
// work and rotated rank breaking ties. Only the observing rank's reverse list
// differs between callers.
inline BatchWork AssignBatch(WorkSegment* segments,std::size_t segment_count,
    std::size_t first,std::size_t ranks,std::size_t slots,std::size_t local_rank,
    Placement* assignments,Worker* heap,long double* totals,LocalTerm* local_terms){
  std::sort(segments,segments+segment_count,[](const WorkSegment& a,const WorkSegment& b){
    return a.work!=b.work?a.work>b.work:a.first_term<b.first_term;
  });
  const auto more_work=[](const Worker& a,const Worker& b){
    if(a.batch_work!=b.batch_work)return a.batch_work>b.batch_work;
    if(a.site_work!=b.site_work)return a.site_work>b.site_work;
    return a.tie>b.tie;
  };
  for(std::size_t i=0;i<ranks;++i){
    const std::size_t rank=(i+first%ranks)%ranks;
    heap[i]={rank,i,0,0,totals[rank]};
  }
  auto* end=heap+ranks;
  std::make_heap(heap,end,more_work);
  BatchWork result;
  for(std::size_t b=0;b<segment_count;++b){
    const auto& segment=segments[b];
    for(std::size_t i=0;i<segment.terms;++i){
      std::pop_heap(heap,end,more_work);
      auto& worker=*--end;
      assignments[segment.first_term+i]={worker.rank,worker.used};
      if(worker.rank==local_rank){
        local_terms[worker.used]={segment.block,segment.physical_first+i};
        ++result.local_terms;
      }
      worker.batch_work+=segment.work;
      worker.site_work+=segment.work;
      totals[worker.rank]=worker.site_work;
      result.maximum=std::max(result.maximum,worker.batch_work);
      result.total+=segment.work;
      if(++worker.used<slots)std::push_heap(heap,++end,more_work);
    }
  }
  return result;
}

}  // namespace sam::platform::zn_moment_panel
#endif
