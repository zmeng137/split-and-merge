#ifndef SAM_MPO_MEASUREMENT_NATIVE_LANE_MODEL_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LANE_MODEL_H_

#include "native_lane_cost.h"
#include <cstdint>

namespace sam::mpo_measurement::lane_model {
using namespace lane_cost;
using Triple=std::array<double,3>;
constexpr double pivot_floor=1e-8;
constexpr std::uint64_t exact_limit=UINT64_C(1)<<53;
inline double Exact(S value) {
  if(value>=exact_limit)throw std::overflow_error("unified telemetry integer outside exact range");
  return double(value);
}
inline void Plus(double& total,double value) {
  Nonnegative(value);total+=value;Nonnegative(total);
}
// [WW,WS,WH,SS,SH,HH], [Wy,Sy,Hy], yy, observations, W/S/H totals, y, protocol.
struct Moments {
  static constexpr S fields=16;
  std::array<double,fields> data{};
  // Store the normalized high/low pair locally. Only the rounded high part is
  // exported at family, MPI and group boundaries. Exact count fields bypass it.
  std::array<double,fields> low{};
  void Accumulate(S i,double value) {
    Nonnegative(value);
    const double old=data[i],high=old+value;
    Nonnegative(high);
    // TwoSum recovers the exact rounding error of old+value. The rounded
    // low-order addition loses O(u^2) of the running total. FastTwoSum then
    // renormalizes the pair (nonnegative high operands dominate its low part).
    const double split=high-old;
    const double error=(old-(high-split))+(value-split);
    const double tail=low[i]+error;
    data[i]=high+tail;Nonnegative(data[i]);
    low[i]=(high-data[i])+tail;
  }
  void Record(const std::array<S,3>& x,double seconds,double protocol) {
    Nonnegative(seconds);Nonnegative(protocol);
    S at=0;
    for(S i=0;i<3;++i) {
      const double xi=Exact(x[i]);
      if(!xi)throw std::invalid_argument("zero GEMM feature");
      for(S j=i;j<3;++j)Accumulate(at++,xi*Exact(x[j]));
      Accumulate(6+i,xi*seconds);
      if(data[11+i]>=double(exact_limit)-xi)throw std::overflow_error("inexact unified work total");
      data[11+i]+=xi;
    }
    if(data[10]>=double(exact_limit)-1)throw std::overflow_error("inexact unified observation count");
    Accumulate(9,seconds*seconds);++data[10];Accumulate(14,seconds);Accumulate(15,protocol);
  }
  void Add(const Moments& other) {
    for(S i=0;i<fields;++i) {
      if(i>=10&&i<=13) {
        if(data[i]>=double(exact_limit)-other.data[i])throw std::overflow_error("inexact pooled unified work total");
        Plus(data[i],other.data[i]);
      } else Accumulate(i,other.data[i]);
    }
  }
};
struct Range {
  std::array<double,2> low{},high{};
  S witness_count=0;
  std::array<std::array<S,3>,3> witnesses{};
  void Include(const std::array<S,3>& x,bool first) {
    for(S i=0;i<2;++i) {
      const double v=double(x[i])/x[2];
      low[i]=first?v:std::min(low[i],v);high[i]=first?v:std::max(high[i],v);
    }
    if(witness_count<witnesses.size()&&std::find(witnesses.begin(),witnesses.begin()+witness_count,x)==witnesses.begin()+witness_count)
      witnesses[witness_count++]=x;
  }
};
struct Publication {
  S local_entries=0,max_entries=0,available_bytes=0,frame=0,receive_capacity=0;
  bool optimized=false;
};
struct Arm {
  std::array<Moments,3> families{};
  std::array<Range,3> coverage{};
  Publication publication;
  S elements=0,surface=0,donor=0;
  double group_grid_seconds=0,pooled_mac_seconds=0;
  void Record(Family family,const std::array<S,3>& x,double library,double protocol,S calls) {
    if(calls!=x[2])throw std::invalid_argument("observed physical GEMM count differs");
    const S i=static_cast<S>(family);
    coverage.at(i).Include(x,!families.at(i).data[10]);
    families[i].Record(x,library,protocol);
  }
  Moments Total()const {
    Moments total;for(const auto& f:families)total.Add(f);return total;
  }
};
struct Law {
  Triple coefficients{};
  unsigned rank=0,active_mask=0;
  double min_pivot=0,rss=0;
  bool supported()const{return rank==3&&active_mask;}
};
// On a unit-diagonal Gram matrix, Cholesky pivots measure residual column energy.
inline Law Fit(const Moments& obs,S replicas=1) {
  Law out;
  const auto& d=obs.data;
  for(double v:d)Nonnegative(v);
  for(S i=10;i<=13;++i)if(d[i]>=double(exact_limit)||d[i]!=std::floor(d[i]))
    throw std::invalid_argument("inexact unified count or work");
  if(!replicas||replicas>S(std::numeric_limits<int>::max()))throw std::invalid_argument("invalid MPI team size");
  const unsigned ij[4][4]={{0,1,2,6},{1,3,4,7},{2,4,5,8},{6,7,8,9}};
  long double scale[4]{},gram[4][4]{},joint_l[4][4]{};
  for(S i=0;i<4;++i)scale[i]=std::sqrt(static_cast<long double>(d[ij[i][i]]));
  // Three compensated accumulation stages, one rounded product, the MPI sum
  // of at most replicas nonzero values and one team-mean division. See the
  // repair report for the entrywise error derivation (epsilon = 2u).
  const long double eta=(16.L+replicas)*std::numeric_limits<double>::epsilon();
  const long double shift=4*(2*eta/(1-eta)+16*std::numeric_limits<long double>::epsilon());
  for(S i=0;i<4;++i)for(S j=0;j<=i;++j) {
    const double cross=d[ij[i][j]];
    if((!scale[i]||!scale[j])&&cross)throw std::invalid_argument("invalid zero-energy unified cross moment");
    gram[i][j]=gram[j][i]=scale[i]&&scale[j]?(cross/scale[i])/scale[j]:0;
    long double pivot=gram[i][j]+(i==j?shift:0);
    for(S k=0;k<j;++k)pivot-=joint_l[i][k]*joint_l[j][k];
    if(i==j) {
      if(!(pivot>0))throw std::invalid_argument("indefinite unified feature/time Gram");
      joint_l[i][j]=std::sqrt(pivot);
    } else joint_l[i][j]=pivot/joint_l[j][j];
  }
  long double best=d[9];
  unsigned selected=0;
  const long double tolerance=256*std::numeric_limits<double>::epsilon()*d[9];
  for(unsigned mask=1;mask<8;++mask) {
    unsigned ids[3]{},k=0;
    for(unsigned i=0;i<3;++i)if(mask&(1U<<i))ids[k++]=i;
    long double l[3][3]{},z[3]{},beta[3]{},min_pivot=1;
    bool regular=true;
    for(unsigned i=0;i<k&&regular;++i) {
      const auto a=ids[i];
      if(!scale[a]){regular=false;break;}
      for(unsigned j=0;j<=i;++j) {
        const auto b=ids[j];
        long double v=gram[a][b];
        for(unsigned t=0;t<j;++t)v-=l[i][t]*l[j][t];
        if(i==j) {
          min_pivot=std::min(min_pivot,v);
          if(v<=pivot_floor){regular=false;break;}
          l[i][j]=std::sqrt(v);
        } else l[i][j]=v/l[j][j];
      }
      if(regular) {
        z[i]=d[6+a]/scale[a];
        for(unsigned j=0;j<i;++j)z[i]-=l[i][j]*z[j];
        z[i]/=l[i][i];
      }
    }
    if(!regular)continue;
    if(k>out.rank||(k==out.rank&&min_pivot>out.min_pivot)) {
      out.rank=k;out.min_pivot=double(min_pivot);
    }
    bool positive=true;
    for(unsigned i=k;i-->0;) {
      auto v=z[i];
      for(unsigned j=i+1;j<k;++j)v-=l[j][i]*beta[j];
      beta[i]=v/l[i][i];
      positive=positive&&std::isfinite(beta[i])&&beta[i]>=0;
    }
    if(!positive)continue;
    // Evaluate the residual directly, using the same joint-PSD error bound
    // for this coefficient vector even if the normal equations are ill-conditioned.
    long double rss=d[9],norm2=d[9];
    for(unsigned i=0;i<k;++i) {
      norm2+=beta[i]*beta[i];
      rss-=2*beta[i]*(d[6+ids[i]]/scale[ids[i]]);
      for(unsigned j=0;j<k;++j)rss+=beta[i]*gram[ids[i]][ids[j]]*beta[j];
    }
    if(rss < -(shift+32*std::numeric_limits<long double>::epsilon())*norm2 || !std::isfinite(rss))
      throw std::invalid_argument("inconsistent unified squared residual");
    rss=std::max(0.L,rss);
    if(rss<best-tolerance||(std::abs(rss-best)<=tolerance&&k<selected)) {
      best=rss;selected=k;out.active_mask=mask;out.coefficients={};
      for(unsigned i=0;i<k;++i) {
        const double c=double(beta[i]/scale[ids[i]]);
        Nonnegative(c);out.coefficients[ids[i]]=c;
      }
    }
  }
  out.rss=double(best);
  return out;
}
inline void CheckTime(double a,double b) {
  Nonnegative(a);Nonnegative(b);
  if(std::abs(a-b)>1e-9*std::max({1.,a,b}))throw std::invalid_argument("inconsistent unified GEMM timing");
}
inline void CheckWork(const Arm& arm,const Features& f,double library,double protocol) {
  const auto d=arm.Total().data;
  if(d[11]!=Exact(f.critical_local_macs)||d[12]!=Exact(f.surface)||d[13]!=Exact(f.gemm_calls))
    throw std::invalid_argument("unified observed and planned tensor features differ");
  CheckTime(d[14],library);CheckTime(d[15],protocol);
}
struct Calibration {
  Law law;
  Model pooled;
  Moments moments;
  S elements=0,telemetry_bytes=0,planner_bytes=0,reference_donor=0,candidate_donor=0;
};
} // namespace sam::mpo_measurement::lane_model
#endif
