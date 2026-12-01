#ifndef SAM_MEASUREMENT_ASYNC_PROGRESS_OUTPUT_H_
#define SAM_MEASUREMENT_ASYNC_PROGRESS_OUTPUT_H_

#include <array>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace sam::measurement {
// One producer, one file-only worker. No MPI, tensors or borrowed records.
// Keep every admitted boundary in order. A full queue applies backpressure;
// it never grows without bound or silently drops completion records.
class AsyncProgressOutput final {
 public:
  using Sink=std::function<void(const std::string&)>;
  static constexpr std::size_t kCapacity=4,kMaximumRecordBytes=64U<<10;
  // Queue, worker/producer strings and conservative string growth allowance.
  // OS thread stack/runtime memory is not a measured cgroup peak.
  static constexpr std::size_t BufferedBytes(){return 2*(kCapacity+2)*kMaximumRecordBytes;}
  explicit AsyncProgressOutput(Sink sink):sink_(std::move(sink)){
    if(!sink_)throw std::invalid_argument("progress output requires a sink");
    worker_=std::thread([this]{Run();});
  }
  ~AsyncProgressOutput()noexcept{try{Finish();}catch(...){}}
  AsyncProgressOutput(const AsyncProgressOutput&)=delete;
  AsyncProgressOutput& operator=(const AsyncProgressOutput&)=delete;
  void Check(){std::lock_guard<std::mutex> lock(mutex_);CheckLocked();}
  void Push(std::string line){
    if(line.size()>kMaximumRecordBytes)throw std::length_error("progress record exceeds bounded output size");
    std::unique_lock<std::mutex> lock(mutex_);
    wake_.wait(lock,[&]{return error_||closed_||count_<kCapacity;});
    CheckLocked();
    if(closed_)throw std::logic_error("progress output is closed");
    queue_[(head_+count_)%kCapacity]=std::move(line);++count_;wake_.notify_all();
  }
  // Called at an existing stage boundary before declaring durable completion.
  void Flush(){
    std::unique_lock<std::mutex> lock(mutex_);
    wake_.wait(lock,[&]{return error_||(!count_&&!writing_);});CheckLocked();
  }
  void Finish(){
    {std::lock_guard<std::mutex> lock(mutex_);closed_=true;wake_.notify_all();}
    if(worker_.joinable())worker_.join();
    Check();
  }
 private:
  void CheckLocked(){if(error_)std::rethrow_exception(error_);}
  void Run()noexcept{
    try{
      for(;;){
        std::string line;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          wake_.wait(lock,[&]{return closed_||count_!=0;});
          if(!count_)return;
          line=std::move(queue_[head_]);head_=(head_+1)%kCapacity;--count_;writing_=true;
          wake_.notify_all();
        }
        sink_(line);
        {std::lock_guard<std::mutex> lock(mutex_);writing_=false;wake_.notify_all();}
      }
    }catch(...){
      std::lock_guard<std::mutex> lock(mutex_);error_=std::current_exception();writing_=false;wake_.notify_all();
    }
  }
  Sink sink_;
  std::array<std::string,kCapacity> queue_;
  std::size_t head_=0,count_=0;
  bool closed_=false,writing_=false;
  std::exception_ptr error_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::thread worker_; // All worker dependencies are initialized before start.
};
} // namespace sam::measurement
#endif
