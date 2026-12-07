#ifndef SAM_MPO_MEASUREMENT_NATIVE_GROUPED_COLUMN_H_
#define SAM_MPO_MEASUREMENT_NATIVE_GROUPED_COLUMN_H_
#include <algorithm>
#include <complex>
#include <cstddef>

namespace sam::mpo_measurement::grouped {
using S=std::size_t;
using C=std::complex<double>;

// Four row-major left-by-right matrices, indexed by 2*out_bit + in_bit.
template<class Spin> void PackSpin(const Spin& spin,C* packed) {
  const S left=spin.left_dim,right=spin.right_dim,stride=left*right;
  for(S l=0;l<left;++l)for(S r=0;r<right;++r) {
    const auto* a=spin.coefficients.data()+(l*4)*right+r;
    const S i=l*right+r;
    packed[i]={a[0]+a[3*right],0};
    packed[stride+i]={a[right],-a[2*right]};
    packed[2*stride+i]={a[right],a[2*right]};
    packed[3*stride+i]={a[0]-a[3*right],0};
  }
}

// Apply to one incoming physical-basis vector and MPO edge index at a time.
// Input and output have independent storage and the bond is the fast index.
inline void ApplySpin(S physical,S spin_index,S left,S right,const C* packed,
                      const C* input,C* output) {
  const S mask=S{1}<<spin_index,stride=left*right;
  std::fill_n(output,physical*right,C{});
  for(S word=0;word<physical;++word) {
    const S in=(word&mask)?1:0;
    const S zero_word=word&~mask;
    for(S l=0;l<left;++l) {
      const C v=input[word*left+l];
      if(v==C{})continue;
      for(S out=0;out<2;++out) {
        const auto* row=packed+(2*out+in)*stride+l*right;
        auto* destination=output+(zero_word+out*mask)*right;
        for(S r=0;r<right;++r)destination[r]+=v*row[r];
      }
    }
  }
}
// The basis has support only on the words of its translation orbit.
// phases[t] = <word[t]|physical_index>, for the same orbit ordering.
template<class Words> C Project(const Words& words,const C* phases,S bond,S beta,
                                const C* computational) {
  C value{};
  for(S t=0;t<words.size();++t)value+=std::conj(phases[t])*computational[words[t]*bond+beta];
  return value;
}
}  // namespace sam::mpo_measurement::grouped
#endif
