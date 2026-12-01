#ifndef SAM_PLATFORM_SCALAPACK_LP64_ABI_H_
#define SAM_PLATFORM_SCALAPACK_LP64_ABI_H_

#include "platform/scalapack_block_cyclic_layout.h"

#include <mpi.h>

extern "C" {

int Csys2blacs_handle(MPI_Comm communicator);
void Cfree_blacs_system_handle(int system_handle);
void Cblacs_gridinit(int *context, const char *order, int process_rows,
                     int process_columns);
void Cblacs_gridinfo(int context, int *process_rows, int *process_columns,
                     int *process_row, int *process_column);
void Cblacs_gridexit(int context);

void pzgemr2d_(const int* rows, const int* columns,
    const sam::platform::ScalapackComplex128* source,const int* source_row,
    const int* source_column,const int* source_descriptor,
    sam::platform::ScalapackComplex128* target,const int* target_row,
    const int* target_column,const int* target_descriptor,const int* context);

// Ordinary complex transpose: target(rows,columns) = source(columns,rows)^T.
void pztranu_(const int* rows,const int* columns,
    const sam::platform::ScalapackComplex128* alpha,
    const sam::platform::ScalapackComplex128* source,const int* source_row,
    const int* source_column,const int* source_descriptor,
    const sam::platform::ScalapackComplex128* beta,
    sam::platform::ScalapackComplex128* target,const int* target_row,
    const int* target_column,const int* target_descriptor);

void descinit_(int *descriptor, const int *rows, const int *columns,
               const int *row_block, const int *column_block,
               const int *source_row, const int *source_column,
               const int *context, const int *leading_dimension, int *info);

void pzgesvd_(
    const char *job_u, const char *job_vt, const int *rows,
    const int *columns, sam::platform::ScalapackComplex128 *matrix,
    const int *matrix_row, const int *matrix_column,
    const int *matrix_descriptor, double *singular_values,
    sam::platform::ScalapackComplex128 *u, const int *u_row,
    const int *u_column, const int *u_descriptor,
    sam::platform::ScalapackComplex128 *vt, const int *vt_row,
    const int *vt_column, const int *vt_descriptor,
    sam::platform::ScalapackComplex128 *work, const int *work_size,
    double *real_work, int *info);

void pzgeqrf_(const int *rows, const int *columns,
              sam::platform::ScalapackComplex128 *matrix,
              const int *matrix_row, const int *matrix_column,
              const int *matrix_descriptor,
              sam::platform::ScalapackComplex128 *tau,
              sam::platform::ScalapackComplex128 *work,
              const int *work_size, int *info);

void pzungqr_(const int *rows, const int *columns, const int *reflectors,
              sam::platform::ScalapackComplex128 *matrix,
              const int *matrix_row, const int *matrix_column,
              const int *matrix_descriptor,
              const sam::platform::ScalapackComplex128 *tau,
              sam::platform::ScalapackComplex128 *work,
              const int *work_size, int *info);

void pzgelqf_(const int *rows, const int *columns,
              sam::platform::ScalapackComplex128 *matrix,
              const int *matrix_row, const int *matrix_column,
              const int *matrix_descriptor,
              sam::platform::ScalapackComplex128 *tau,
              sam::platform::ScalapackComplex128 *work,
              const int *work_size, int *info);

void pzunglq_(const int *rows, const int *columns, const int *reflectors,
              sam::platform::ScalapackComplex128 *matrix,
              const int *matrix_row, const int *matrix_column,
              const int *matrix_descriptor,
              const sam::platform::ScalapackComplex128 *tau,
              sam::platform::ScalapackComplex128 *work,
              const int *work_size, int *info);

void pzunmqr_(const char* side,const char* trans,const int* rows,
    const int* columns,const int* reflectors,
    sam::platform::ScalapackComplex128* matrix,const int* matrix_row,
    const int* matrix_column,const int* matrix_descriptor,
    const sam::platform::ScalapackComplex128* tau,
    sam::platform::ScalapackComplex128* target,const int* target_row,
    const int* target_column,const int* target_descriptor,
    sam::platform::ScalapackComplex128* work,const int* work_size,int* info);
void pzunmlq_(const char* side,const char* trans,const int* rows,
    const int* columns,const int* reflectors,
    sam::platform::ScalapackComplex128* matrix,const int* matrix_row,
    const int* matrix_column,const int* matrix_descriptor,
    const sam::platform::ScalapackComplex128* tau,
    sam::platform::ScalapackComplex128* target,const int* target_row,
    const int* target_column,const int* target_descriptor,
    sam::platform::ScalapackComplex128* work,const int* work_size,int* info);

void pzgemm_(const char *transpose_a, const char *transpose_b,
             const int *rows, const int *columns, const int *inner,
             const sam::platform::ScalapackComplex128 *alpha,
             const sam::platform::ScalapackComplex128 *matrix_a,
             const int *matrix_a_row, const int *matrix_a_column,
             const int *matrix_a_descriptor,
             const sam::platform::ScalapackComplex128 *matrix_b,
             const int *matrix_b_row, const int *matrix_b_column,
             const int *matrix_b_descriptor,
             const sam::platform::ScalapackComplex128 *beta,
             sam::platform::ScalapackComplex128 *matrix_c,
             const int *matrix_c_row, const int *matrix_c_column,
             const int *matrix_c_descriptor);

}  // extern "C"

#endif  // SAM_PLATFORM_SCALAPACK_LP64_ABI_H_
