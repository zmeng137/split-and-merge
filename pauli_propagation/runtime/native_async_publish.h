#ifndef SAM_MPO_MEASUREMENT_NATIVE_ASYNC_PUBLISH_H_
#define SAM_MPO_MEASUREMENT_NATIVE_ASYNC_PUBLISH_H_
#include <array>
#include <algorithm>
#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <memory>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <vector>
namespace sam::mpo_measurement::async_publish {
using S=std::size_t;
inline double Now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
struct Record {std::string path,body;S kind=0;bool replace=false;S accounted=0;};
struct Statistics {
  S coalesced=0,dropped_progress=0,max_bytes=0;
  std::array<S,3> writes{},bytes{};
  std::array<double,3> publication_seconds{};
  double backpressure_seconds=0,drain_seconds=0;
};
// Only owned bytes reach this worker. MPI, tensor pointers and the ledger stay
// on the main thread. At most eight immutable records plus one latest status.
class Writer {
  S cap_,bytes_=0;std::function<void(const Record&)> publish_;
  std::mutex mutex_;std::condition_variable wake_;
  std::deque<Record> queue_;std::unique_ptr<Record> latest_;
  bool closing_=false,joined_=false;pthread_t thread_{};
  std::exception_ptr error_;Statistics stats_;
  static S Size(const Record& record){
    if(record.body.capacity()>SIZE_MAX-record.path.capacity())throw std::length_error("publication size overflow");
    return record.body.capacity()+record.path.capacity();
  }
  void Rethrow()const{if(error_)std::rethrow_exception(error_);}
  static void* Run(void* self)noexcept{static_cast<Writer*>(self)->Loop();return nullptr;}
  void Loop()noexcept{
    try{
      for(;;){
        Record record;
        {std::unique_lock<std::mutex> lock(mutex_);
          wake_.wait(lock,[&]{return closing_||!queue_.empty()||latest_;});
          if(queue_.empty()&&!latest_){if(closing_)break;continue;}
          if(!queue_.empty()){record=std::move(queue_.front());queue_.pop_front();}
          else{record=std::move(*latest_);latest_.reset();}
        }
        const double started=Now();publish_(record);const double seconds=Now()-started;
        {std::lock_guard<std::mutex> lock(mutex_);
          ++stats_.writes.at(record.kind);stats_.bytes.at(record.kind)+=record.body.size();
          stats_.publication_seconds.at(record.kind)+=seconds;
          bytes_-=record.accounted;wake_.notify_all();
        }
      }
    }catch(...){std::lock_guard<std::mutex> lock(mutex_);error_=std::current_exception();closing_=true;wake_.notify_all();}
  }
 public:
  static constexpr S StackBytes=1u<<20,DefaultCap=256u<<10;
  static constexpr S ReservationBytes=StackBytes+2*DefaultCap+65536;
  Writer(S cap,std::function<void(const Record&)> publish):cap_(cap),publish_(std::move(publish)){
    if(!cap||!publish_)throw std::invalid_argument("invalid publication writer");
    pthread_attr_t attr;
    if(pthread_attr_init(&attr))throw std::runtime_error("publication thread attributes");
    const int stack=pthread_attr_setstacksize(&attr,StackBytes);
    // winpthreads reports ENOTSUP for explicit guards; Windows supplies its
    // native stack guard. Linux production requires the explicit guard.
#if defined(_WIN32)
    const int guard=0;
#else
    const int guard=stack?0:pthread_attr_setguardsize(&attr,4096);
#endif
    const int created=(stack||guard)?-1:pthread_create(&thread_,&attr,&Run,this);
    pthread_attr_destroy(&attr);
    if(created)throw std::runtime_error("publication worker creation stack="+std::to_string(stack)+
        " guard="+std::to_string(guard)+" create="+std::to_string(created));
  }
  Writer(const Writer&)=delete;
  ~Writer(){if(!joined_){try{(void)Finish();}catch(...){}}}
  void Check(){std::lock_guard<std::mutex> lock(mutex_);Rethrow();}
  void Post(Record record){
    const S size=Size(record);if(size>cap_||record.kind>=3)throw std::length_error("publication exceeds bounded envelope");
    record.accounted=size;
    std::unique_lock<std::mutex> lock(mutex_);Rethrow();
    if(closing_)throw std::logic_error("publication after close");
    if(record.replace){
      if(latest_){bytes_-=latest_->accounted;latest_.reset();++stats_.coalesced;}
      if(size>cap_-bytes_){++stats_.dropped_progress;return;}
      latest_=std::make_unique<Record>(std::move(record));
    }else{
      const double waiting=Now();
      wake_.wait(lock,[&]{return error_||(queue_.size()<8&&size<=cap_-bytes_);});
      stats_.backpressure_seconds+=Now()-waiting;Rethrow();queue_.push_back(std::move(record));
    }
    bytes_+=size;stats_.max_bytes=std::max(stats_.max_bytes,bytes_);wake_.notify_all();
  }
  Statistics Finish(){
    const double started=Now();
    {std::lock_guard<std::mutex> lock(mutex_);closing_=true;wake_.notify_all();}
    if(!joined_){if(pthread_join(thread_,nullptr))throw std::runtime_error("publication worker join");joined_=true;}
    std::lock_guard<std::mutex> lock(mutex_);Rethrow();
    stats_.drain_seconds+=Now()-started;return stats_;
  }
};
}
#endif
