#define SAM_ZN_MOMENT_COLUMN_INTERVAL 1
// Private local-BLAS kernels. Input and scratch panels are column-major.
using Coefficients=std::array<std::array<double,3>,3>;
Coefficients MomentCoefficients(double m){
  return {{{{1,m,m*m}},{{0,1,2*m}},{{0,0,1}}}};
}

void AccumulatePhysicalMomentColumns(const symmetry::ZnTensorBlock& block,S lda,S first,S last,
    double m,const Complex* a,const Complex* left,Complex* right,
    Complex* temporary,Complex* gram){
  constexpr char normal='N',adjoint='C';
  const Complex one{1,0},zero{0,0};
  const int l=static_cast<int>(block.left_size),r=static_cast<int>(block.right_size);
  const int width=static_cast<int>(last-first);
  if(!width)return;
  const int input_stride=static_cast<int>(lda);
  const S left_square=block.left_size*block.left_size,right_square=block.right_size*(last-first);
  const auto coefficient=MomentCoefficients(m);
  for(S source=0;source<3;++source){
    const auto* e=left+source*left_square;
    zgemm_(&normal,&normal,&l,&width,&l,&one,e,&l,a+first*lda,&input_stride,&zero,temporary,&l);
    zgemm_(&adjoint,&normal,&r,&width,&l,&one,a,&input_stride,temporary,&l,&zero,gram,&r);
    for(S target=source;target<3;++target)if(coefficient[source][target]!=0){
      auto* y=right+target*right_square;
      for(S i=0;i<right_square;++i)y[i]+=coefficient[source][target]*gram[i];
    }
  }
}

// The caller certifies E0=I on both bonds. Keep its contributions to the
// weighted channels in the two L-by-R panels before the adjoint products.
void AccumulateCanonicalPhysicalMomentColumns(const symmetry::ZnTensorBlock& block,S lda,S first_column,S last_column,
    double m,const Complex* a,const Complex* left,Complex* right,
    Complex* first,Complex* second){
  constexpr char normal='N',adjoint='C';
  const Complex one{1,0},zero{0,0};
  const int l=static_cast<int>(block.left_size),r=static_cast<int>(block.right_size);
  const int width=static_cast<int>(last_column-first_column);
  if(!width)return;
  const int input_stride=static_cast<int>(lda);
  const S left_square=block.left_size*block.left_size,right_square=block.right_size*(last_column-first_column);
  zgemm_(&normal,&normal,&l,&width,&l,&one,left+left_square,&l,a+first_column*lda,&input_stride,&zero,first,&l);
  zgemm_(&normal,&normal,&l,&width,&l,&one,left+2*left_square,&l,a+first_column*lda,&input_stride,&zero,second,&l);
  const double twice_weight=2*m,square_weight=m*m;
  for(S j=0;j<last_column-first_column;++j)for(S i=0;i<block.left_size;++i){
    const S at=i+j*block.left_size;
    const auto amplitude=a[i+(first_column+j)*lda];
    second[at]+=twice_weight*first[at]+square_weight*amplitude;
    first[at]+=m*amplitude;
  }
  zgemm_(&adjoint,&normal,&r,&width,&l,&one,a,&input_stride,first,&l,&one,right+right_square,&r);
  zgemm_(&adjoint,&normal,&r,&width,&l,&one,a,&input_stride,second,&l,&one,right+2*right_square,&r);
}

// Full-width consumers use the exact same formulas and scratch contract.
void AccumulatePhysicalMoment(const symmetry::ZnTensorBlock& block,S lda,
    double m,const Complex* a,const Complex* left,Complex* right,
    Complex* temporary,Complex* gram){
  AccumulatePhysicalMomentColumns(block,lda,0,block.right_size,m,a,left,right,temporary,gram);
}
void AccumulateCanonicalPhysicalMoment(const symmetry::ZnTensorBlock& block,S lda,
    double m,const Complex* a,const Complex* left,Complex* right,
    Complex* first,Complex* second){
  AccumulateCanonicalPhysicalMomentColumns(block,lda,0,block.right_size,m,a,left,right,first,second);
}
