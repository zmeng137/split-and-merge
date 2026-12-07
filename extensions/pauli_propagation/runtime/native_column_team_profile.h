#ifndef SAM_MPO_MEASUREMENT_NATIVE_COLUMN_TEAM_PROFILE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_COLUMN_TEAM_PROFILE_H_
#include "linalg/memory_budget.h"
#include <array>
#include <list>
#include <stdexcept>
#include <memory>

namespace sam::mpo_measurement {
struct ColumnTeamSelection {
  std::size_t column=0,group=0,groups=1;
  std::array<std::size_t,2> grid{};
  std::array<double,6> grid_cost{}; // MAC, scan entries, SUMMA/route/stage/merge bytes
  double grid_planning_seconds=0;
};
// All statistics of one batch append to the same bounded pages. A page is
// paid only when actual execution exhausts the preceding one. Each view links
// its own recorded sites, so returning one view keeps its allocations alive.
class ColumnTeamSelections {
  struct Entry {ColumnTeamSelection value;Entry* next=nullptr;};
 public:
  class Pool {
    using S=std::size_t;
    struct Page {
      local::MemoryReservation lease;
      std::unique_ptr<Entry[]> data;
      Page(local::MemoryReservation held,S width):lease(std::move(held)),data(std::make_unique<Entry[]>(width)){}
    };
   public:
    static S HeaderBytes(S views){return local::CheckedAdd({256,local::CheckedMultiply({views,S{128}})});}
    static S PageBytes(S width){return local::CheckedAdd({128,local::CheckedMultiply({width,sizeof(Entry)})});}
    static std::shared_ptr<Pool> Create(const std::shared_ptr<local::MemoryLedger>& ledger,S views,S width,S max_pages){
      auto header=ledger->ReserveWorkspace(HeaderBytes(views));
      return std::make_shared<Pool>(std::move(header),ledger,width,max_pages);
    }
    Pool(local::MemoryReservation header,const std::shared_ptr<local::MemoryLedger>& ledger,S width,S max_pages)
      :header_(std::move(header)),ledger_(ledger),width_(width),pages_limit_(max_pages){
      if(!width||!max_pages)throw std::invalid_argument("empty column team profile geometry");
    }
    S NextBytes()const{return free_?0:PageBytes(width_);}
    S RemainingBytes()const{return local::CheckedMultiply({pages_limit_-pages_.size(),PageBytes(width_)});}
    void Prepare(){
      if(free_)return;
      if(pages_.size()==pages_limit_)throw std::length_error("MPO batch team profile capacity exhausted");
      auto lease=ledger_->ReserveWorkspace(PageBytes(width_));
      pages_.emplace_back(std::move(lease),width_);free_=width_;
    }
    Entry* Append(const ColumnTeamSelection& value){
      if(!free_)throw std::logic_error("MPO site selection was not admitted");
      auto& slot=pages_.back().data[width_-free_];--free_;slot.value=value;return &slot;
    }
   private:
    local::MemoryReservation header_;
    std::shared_ptr<local::MemoryLedger> ledger_;
    S width_,pages_limit_,free_=0;
    std::list<Page> pages_;
  };
  struct Iterator {
    const Entry* entry;
    const ColumnTeamSelection& operator*()const{return entry->value;}
    Iterator& operator++(){entry=entry->next;return *this;}
    bool operator!=(const Iterator& rhs)const{return entry!=rhs.entry;}
  };
  explicit ColumnTeamSelections(std::shared_ptr<Pool> pool):pool_(std::move(pool)){}
  ColumnTeamSelections(const ColumnTeamSelections&)=delete;
  void Prepare(){pool_->Prepare();}
  std::size_t NextBytes()const{return pool_->NextBytes();}
  void push_back(const ColumnTeamSelection& value){
    Entry* slot=pool_->Append(value);
    if(last_)last_->next=slot;else first_=slot;
    last_=slot;++size_;
  }
  Iterator begin()const{return {first_};}
  Iterator end()const{return {nullptr};}
  std::size_t size()const{return size_;}
  const ColumnTeamSelection& back()const{return at(size_-1);}
  const ColumnTeamSelection& at(std::size_t i)const{
    if(i>=size_)throw std::out_of_range("MPO team selection index");
    if(i+1==size_)return last_->value;
    auto* entry=first_;while(i--)entry=entry->next;return entry->value;
  }
 private:
  std::shared_ptr<Pool> pool_;
  Entry* first_=nullptr;
  Entry* last_=nullptr;
  std::size_t size_=0;
};
struct ColumnTeamProfile {
  explicit ColumnTeamProfile(const std::shared_ptr<ColumnTeamSelections::Pool>& pool):selections(pool){}
  ColumnTeamSelections selections;
};
}
#endif
