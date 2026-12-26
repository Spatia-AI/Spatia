/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-train.cu
 *
 */

/* The windows of one step of training computed on a graphics card with CUDA.
 * tools/lm-train.c built with BN_CUDA hands them over here through
 * bn_lm_trainer_batch. Everything else, which is reading the text, drawing the
 * windows, clipping, Adam, the decay, the limit and saving, is done by the
 * library on the processor as before. The numbers are float, so the library
 * has to be built with REAL=float, which make cuda does.
 *
 * The formulas are those of bn_lm_loss in src/language.c and of
 * bn_rnn_forward and bn_rnn_backward in src/recurrent.c, for a model with a
 * middle layer of the readout, without LayerNorm and without dropout. The
 * library adds some of the sums in double and here all sums are float, so the
 * results differ in the last digits. Atomic operations are not used, so the
 * same run gives the same numbers every time.
 *
 * A window is a row block of L rows, and row r = b L + t belongs to the place t
 * of window b. The matrix products go through cuBLAS.
 */

extern "C" {
#include "spatia.h"
}
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREADS    256
#define CHECK_MOST 1e-3   /* largest relative difference of the gradients in the check */

#define CUDA( call ) cudaCheck( ( call ), __FILE__, __LINE__ )
#define BLAS( call ) blasCheck( ( call ), __FILE__, __LINE__ )

static void cudaCheck( cudaError_t error, const char *file, int line )
{
   if( error != cudaSuccess )
   {
      printf( "CUDA: %s (%s:%d)\n", cudaGetErrorString( error ), file, line );
      exit( 1 );
   }
}

static void blasCheck( cublasStatus_t status, const char *file, int line )
{
   if( status != CUBLAS_STATUS_SUCCESS )
   {
      printf( "cuBLAS: error %d (%s:%d)\n", ( int ) status, file, line );
      exit( 1 );
   }
}

typedef struct
{
   int            H, D, V, m, G, head, reach, L, batch, rows, crossSize;
   size_t         np;
   /* Places of the parts in the buffer of the parameters, as in the library. */
   size_t         W, C, U, b, Vg, c, table, A, a, O, o;
   cublasHandle_t blas;
   int           *hostTok;   /* batch x ( L + 1 ) */
   float         *hostLoss;  /* rows */
   /* On the card. */
   float         *p, *grad;
   int           *tok;       /* tokens of the windows, batch x ( L + 1 ) */
   int           *rowAt;     /* start of the row of neuron i among the weights C, H */
   int           *rowFar;    /* neurons of the earlier groups read by neuron i, H */
   int           *owner;     /* neuron of every weight C, crossSize */
   float         *x;         /* inputs, rows x D */
   float         *ux;        /* U x + b, rows x H */
   float         *vx;        /* V x + c, the arguments of the gates, rows x G */
   float         *h;         /* states, batch x ( L + 1 ) x H, h[ b ][ 0 ] = 0 */
   float         *cand;      /* tanh( ... ), rows x H */
   float         *gate;      /* rows x H */
   float         *hs;        /* the state after every token, rows x H */
   float         *z;         /* middle layer of the readout, rows x head */
   float         *lg;        /* scores, then dL/dscores, rows x V */
   float         *loss;      /* -ln prob of the right token, rows */
   float         *dz;        /* rows x head */
   float         *gh;        /* dL/dh from the readout, rows x H */
   float         *g;         /* dL/dh_{t+1} carried back, batch x H */
   float         *gf;        /* g with the readout added, batch x H */
   float         *ds;        /* dL/d( argument of tanh ), rows x H */
   float         *dag;       /* dL/d( argument of the gate ), rows x G */
   float         *gx;        /* dL/dx, rows x D */
} cudaRun;

/* The number of earlier groups read by group blk, as in src/recurrent.c. */
static int reads( int reach, int blk )
{
   return IIF( reach > 0 && reach < blk, reach, blk );
}

static int readsBefore( int reach, int blk )
{
   if( reach <= 0 || blk <= reach + 1 )
      return blk * ( blk - 1 ) / 2;

   return reach * ( reach + 1 ) / 2 + ( blk - reach - 1 ) * reach;
}

static int blocks( size_t n )
{
   return ( int )( ( n + THREADS - 1 ) / THREADS );
}

static float *cardFloats( size_t n )
{
   float *a;

   CUDA( cudaMalloc( &a, n * sizeof( float ) ) );
   CUDA( cudaMemset( a, 0, n * sizeof( float ) ) );
   return a;
}

static int *cardInts( size_t n )
{
   int *a;

   CUDA( cudaMalloc( &a, n * sizeof( int ) ) );
   return a;
}

/* C = op( A ) op( B ) + beta C for matrices kept row by row: op( A ) is M x K,
 * op( B ) is K x N, and lda, ldb and ldc are the lengths of the stored rows.
 * cuBLAS keeps matrices column by column, so it computes C^T = op( B )^T op( A )^T.
 */
static void gemm( cudaRun *run, int ta, int tb, int M, int N, int K, const float *A, int lda, const float *B,
                  int ldb, float beta, float *C, int ldc )
{
   const float one = 1;

   BLAS( cublasSgemm( run->blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &one,
                      B, ldb, A, lda, &beta, C, ldc ) );
}

/* ---------------------------------------------------------------------------------------------
   Kernels
   --------------------------------------------------------------------------------------------- */

/* Every row of out[ rows x cols ] becomes vec[ cols ]. */
__global__ void fillRows( float *out, const float *vec, int rows, int cols )
{
   size_t n = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( n < ( size_t ) rows * cols )
      out[ n ] = vec[ n % cols ];
}

/* out[ j ] = sum of the column j of A[ rows x cols ], the rows added in order. */
__global__ void columnSums( const float *A, int rows, int cols, float *out )
{
   int   j = blockIdx.x * blockDim.x + threadIdx.x;
   float s = 0;

   if( j >= cols )
      return;
   for( int r = 0; r < rows; ++r )
      s += A[ ( size_t ) r * cols + j ];
   out[ j ] = s;
}

__global__ void embed( float *x, const float *table, const int *tok, int L, int D, int rows )
{
   size_t n = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;
   int    r, b, t, k;

   if( n >= ( size_t ) rows * D )
      return;
   r = ( int )( n / D );
   k = ( int )( n % D );
   b = r / L;
   t = r % L;
   x[ n ] = table[ ( size_t ) tok[ b * ( L + 1 ) + t ] * D + k ];
}

/* One step of the state for all windows, the place t. */
__global__ void stepForward( const float *W, const float *C, const int *rowAt, const int *rowFar, const float *ux,
                             const float *vx, float *h, float *cand, float *gate, int t, int L, int H, int m, int G,
                             int batch )
{
   int          n = blockIdx.x * blockDim.x + threadIdx.x;
   int          b, i, blk, r, far;
   float       *hp;   /* the state at the place t, and hp + H the next one */
   const float *row;
   const float *from;
   float        s, cd, g;

   if( n >= batch * H )
      return;
   b = n / H;
   i = n % H;
   blk = i / m;
   r = b * L + t;
   hp = h + ( ( size_t ) b * ( L + 1 ) + t ) * H;

   s = ux[ ( size_t ) r * H + i ];
   for( int j = 0; j < m; ++j )
      s += W[ ( size_t ) i * m + j ] * hp[ blk * m + j ];
   far = rowFar[ i ];
   row = C + rowAt[ i ];
   from = hp + blk * m - far;
   for( int j = 0; j < far; ++j )
      s += row[ j ] * from[ j ];

   cd = tanhf( s );
   g = 1 / ( 1 + expf( -vx[ ( size_t ) r * G + blk ] ) );
   cand[ ( size_t ) r * H + i ] = cd;
   gate[ ( size_t ) r * H + i ] = g;
   hp[ H + i ] = g * hp[ i ] + ( 1 - g ) * cd;
}

__global__ void tanhAll( float *a, size_t n )
{
   size_t k = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( k < n )
      a[ k ] = tanhf( a[ k ] );
}

/* One block for every row: softmax of the scores, the loss of the right token
 * and dL/dscores = ( prob - hit ) / L in place of the scores.
 */
__global__ void softmaxRows( float *lg, float *loss, const int *tok, int L, int V )
{
   __shared__ float part[ THREADS ];
   int              r = blockIdx.x;
   int              b = r / L;
   int              t = r % L;
   int              target = tok[ b * ( L + 1 ) + t + 1 ];
   float           *row = lg + ( size_t ) r * V;
   float            top = -INFINITY;
   float            sum = 0;

   for( int j = threadIdx.x; j < V; j += blockDim.x )
      top = fmaxf( top, row[ j ] );
   part[ threadIdx.x ] = top;
   __syncthreads();
   for( int w = blockDim.x / 2; w > 0; w /= 2 )
   {
      if( threadIdx.x < w )
         part[ threadIdx.x ] = fmaxf( part[ threadIdx.x ], part[ threadIdx.x + w ] );
      __syncthreads();
   }
   top = part[ 0 ];
   __syncthreads();

   for( int j = threadIdx.x; j < V; j += blockDim.x )
      sum += expf( row[ j ] - top );
   part[ threadIdx.x ] = sum;
   __syncthreads();
   for( int w = blockDim.x / 2; w > 0; w /= 2 )
   {
      if( threadIdx.x < w )
         part[ threadIdx.x ] += part[ threadIdx.x + w ];
      __syncthreads();
   }
   sum = part[ 0 ];

   if( threadIdx.x == 0 )
      loss[ r ] = logf( sum ) + top - row[ target ];
   __syncthreads();

   for( int j = threadIdx.x; j < V; j += blockDim.x )
      row[ j ] = ( expf( row[ j ] - top ) / sum - IIF( j == target, 1.0f, 0.0f ) ) / L;
}

/* dz = dL/dz ( 1 - z^2 ), the derivative through tanh. */
__global__ void throughTanh( float *dz, const float *z, size_t n )
{
   size_t k = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( k < n )
      dz[ k ] *= 1 - z[ k ] * z[ k ];
}

/* The first half of a step back through the state at the place t: the whole
 * g = dL/dh_{t+1} and ds = dL/d( argument of tanh ).
 */
__global__ void stepBackA( const float *g, const float *gh, const float *cand, const float *gate, float *gf,
                           float *ds, int t, int L, int H, int batch )
{
   int    n = blockIdx.x * blockDim.x + threadIdx.x;
   int    b, i;
   size_t k;
   float  gi, gt, cd;

   if( n >= batch * H )
      return;
   b = n / H;
   i = n % H;
   k = ( size_t )( b * L + t ) * H + i;
   gi = g[ n ] + gh[ k ];
   gt = gate[ k ];
   cd = cand[ k ];
   gf[ n ] = gi;
   ds[ k ] = gi * ( 1 - gt ) * ( 1 - cd * cd );
}

/* The second half: dL/dh_t, which is carried to the place t - 1, collected from
 * every neuron that reads neuron j, and the derivative of the gate of a group.
 */
__global__ void stepBackB( const float *W, const float *C, const int *rowAt, const int *rowFar, const float *h,
                           const float *cand, const float *gate, const float *gf, const float *ds, float *g,
                           float *dag, int t, int L, int H, int m, int G, int reach, int batch )
{
   int          n = blockIdx.x * blockDim.x + threadIdx.x;
   int          b, j, blk, last;
   size_t       r;
   const float *dsr;
   float        back;

   if( n >= batch * H )
      return;
   b = n / H;
   j = n % H;
   blk = j / m;
   r = ( size_t ) b * L + t;
   dsr = ds + r * H;

   back = gf[ n ] * gate[ r * H + j ];   /* the part kept by the gate */
   for( int i = blk * m; i < ( blk + 1 ) * m; ++i )
      back += W[ ( size_t ) i * m + j % m ] * dsr[ i ];

   last = IIF( reach > 0 && blk + reach < G - 1, blk + reach, G - 1 );
   for( int bi = blk + 1; bi <= last; ++bi )
   {
      for( int k = 0; k < m; ++k )
      {
         int i = bi * m + k;
         int first = bi * m - rowFar[ i ];

         if( j >= first )
            back += C[ rowAt[ i ] + j - first ] * dsr[ i ];
      }
   }
   g[ n ] = back;

   if( j % m == 0 )
   {
      const float *hp = h + ( ( size_t ) b * ( L + 1 ) + t ) * H;
      float        da = 0;

      for( int i = j; i < j + m; ++i )
      {
         float gt = gate[ r * H + i ];

         da += gf[ b * H + i ] * ( hp[ i ] - cand[ r * H + i ] ) * gt * ( 1 - gt );
      }
      dag[ r * G + blk ] = da;
   }
}

/* dW[ i ][ j ] = sum over the rows of ds[ i ] h_t[ blk m + j ]. */
__global__ void gradW( float *dW, const float *ds, const float *h, int L, int H, int m, int batch )
{
   int   n = blockIdx.x * blockDim.x + threadIdx.x;
   int   i, src;
   float s = 0;

   if( n >= H * m )
      return;
   i = n / m;
   src = i / m * m + n % m;
   for( int b = 0; b < batch; ++b )
   {
      for( int t = 0; t < L; ++t )
         s += ds[ ( size_t )( b * L + t ) * H + i ] * h[ ( ( size_t ) b * ( L + 1 ) + t ) * H + src ];
   }
   dW[ n ] = s;
}

/* The same for the weights between the groups. */
__global__ void gradC( float *dC, const float *ds, const float *h, const int *owner, const int *rowAt,
                       const int *rowFar, int L, int H, int m, int crossSize, int batch )
{
   int   q = blockIdx.x * blockDim.x + threadIdx.x;
   int   i, src;
   float s = 0;

   if( q >= crossSize )
      return;
   i = owner[ q ];
   src = i / m * m - rowFar[ i ] + q - rowAt[ i ];
   for( int b = 0; b < batch; ++b )
   {
      for( int t = 0; t < L; ++t )
         s += ds[ ( size_t )( b * L + t ) * H + i ] * h[ ( ( size_t ) b * ( L + 1 ) + t ) * H + src ];
   }
   dC[ q ] = s;
}

/* dTable[ v ][ k ] = sum of dL/dx over the places that read token v, in the
 * order of the rows.
 */
__global__ void gradTable( float *dTable, const float *gx, const int *tok, int L, int D, int V, int rows )
{
   size_t n = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;
   int    v, k;
   float  s = 0;

   if( n >= ( size_t ) V * D )
      return;
   v = ( int )( n / D );
   k = ( int )( n % D );
   for( int r = 0; r < rows; ++r )
   {
      if( tok[ r / L * ( L + 1 ) + r % L ] == v )
         s += gx[ ( size_t ) r * D + k ];
   }
   dTable[ n ] = s;
}

/* ---------------------------------------------------------------------------------------------
   The windows of one step
   --------------------------------------------------------------------------------------------- */

extern "C" double bn_cuda_batch( void *cargo, const real *p, const bn_token *ids, const long *at, int batch, int L,
                                 real *grad )
{
   cudaRun *run = ( cudaRun * ) cargo;
   int      H = run->H, D = run->D, V = run->V, G = run->G, head = run->head, rows = run->rows;
   double   loss = 0;

   if( batch != run->batch || L != run->L )
      return -1;

   for( int b = 0; b < batch; ++b )
   {
      for( int t = 0; t <= L; ++t )
         run->hostTok[ b * ( L + 1 ) + t ] = ids[ at[ b ] + t ];
   }
   CUDA( cudaMemcpy( run->tok, run->hostTok, sizeof( int ) * batch * ( L + 1 ), cudaMemcpyHostToDevice ) );
   CUDA( cudaMemcpy( run->p, p, sizeof( float ) * run->np, cudaMemcpyHostToDevice ) );
   CUDA( cudaMemset( run->grad, 0, sizeof( float ) * run->np ) );
   CUDA( cudaMemset( run->h, 0, sizeof( float ) * batch * ( L + 1 ) * H ) );

   /* Forward: the inputs, U x + b and V x + c for all places at once, then the
    * steps of the state one after another, then the readout for all places.
    */
   embed<<<blocks( ( size_t ) rows * D ), THREADS>>>( run->x, run->p + run->table, run->tok, L, D, rows );
   fillRows<<<blocks( ( size_t ) rows * H ), THREADS>>>( run->ux, run->p + run->b, rows, H );
   gemm( run, 0, 1, rows, H, D, run->x, D, run->p + run->U, D, 1, run->ux, H );
   fillRows<<<blocks( ( size_t ) rows * G ), THREADS>>>( run->vx, run->p + run->c, rows, G );
   gemm( run, 0, 1, rows, G, D, run->x, D, run->p + run->Vg, D, 1, run->vx, G );

   for( int t = 0; t < L; ++t )
      stepForward<<<blocks( ( size_t ) batch * H ), THREADS>>>( run->p + run->W, run->p + run->C, run->rowAt,
                                                                run->rowFar, run->ux, run->vx, run->h, run->cand,
                                                                run->gate, t, L, H, run->m, G, batch );

   CUDA( cudaMemcpy2D( run->hs, sizeof( float ) * L * H, run->h + H, sizeof( float ) * ( L + 1 ) * H,
                       sizeof( float ) * L * H, batch, cudaMemcpyDeviceToDevice ) );
   fillRows<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->z, run->p + run->a, rows, head );
   gemm( run, 0, 1, rows, head, H, run->hs, H, run->p + run->A, H, 1, run->z, head );
   tanhAll<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->z, ( size_t ) rows * head );
   fillRows<<<blocks( ( size_t ) rows * V ), THREADS>>>( run->lg, run->p + run->o, rows, V );
   gemm( run, 0, 1, rows, V, head, run->z, head, run->p + run->O, head, 1, run->lg, V );
   softmaxRows<<<rows, THREADS>>>( run->lg, run->loss, run->tok, L, V );

   /* Back through the readout. */
   gemm( run, 1, 0, V, head, rows, run->lg, V, run->z, head, 0, run->grad + run->O, head );
   columnSums<<<blocks( V ), THREADS>>>( run->lg, rows, V, run->grad + run->o );
   gemm( run, 0, 0, rows, head, V, run->lg, V, run->p + run->O, head, 0, run->dz, head );
   throughTanh<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->dz, run->z, ( size_t ) rows * head );
   columnSums<<<blocks( head ), THREADS>>>( run->dz, rows, head, run->grad + run->a );
   gemm( run, 1, 0, head, H, rows, run->dz, head, run->hs, H, 0, run->grad + run->A, H );
   gemm( run, 0, 0, rows, H, head, run->dz, head, run->p + run->A, H, 0, run->gh, H );

   /* Back through the state, from the last place to the first. */
   CUDA( cudaMemset( run->g, 0, sizeof( float ) * batch * H ) );
   for( int t = L - 1; t >= 0; --t )
   {
      stepBackA<<<blocks( ( size_t ) batch * H ), THREADS>>>( run->g, run->gh, run->cand, run->gate, run->gf, run->ds,
                                                              t, L, H, batch );
      stepBackB<<<blocks( ( size_t ) batch * H ), THREADS>>>( run->p + run->W, run->p + run->C, run->rowAt,
                                                              run->rowFar, run->h, run->cand, run->gate, run->gf,
                                                              run->ds, run->g, run->dag, t, L, H, run->m, G,
                                                              run->reach, batch );
   }

   /* The gradients of the weights of the state and of the table of tokens. */
   columnSums<<<blocks( H ), THREADS>>>( run->ds, rows, H, run->grad + run->b );
   gemm( run, 1, 0, H, D, rows, run->ds, H, run->x, D, 0, run->grad + run->U, D );
   columnSums<<<blocks( G ), THREADS>>>( run->dag, rows, G, run->grad + run->c );
   gemm( run, 1, 0, G, D, rows, run->dag, G, run->x, D, 0, run->grad + run->Vg, D );
   gradW<<<blocks( ( size_t ) H * run->m ), THREADS>>>( run->grad + run->W, run->ds, run->h, L, H, run->m, batch );
   if( run->crossSize > 0 )
      gradC<<<blocks( run->crossSize ), THREADS>>>( run->grad + run->C, run->ds, run->h, run->owner, run->rowAt,
                                                    run->rowFar, L, H, run->m, run->crossSize, batch );
   gemm( run, 0, 0, rows, D, H, run->ds, H, run->p + run->U, D, 0, run->gx, D );
   gemm( run, 0, 0, rows, D, G, run->dag, G, run->p + run->Vg, D, 1, run->gx, D );
   gradTable<<<blocks( ( size_t ) V * D ), THREADS>>>( run->grad + run->table, run->gx, run->tok, L, D, V, rows );
   CUDA( cudaGetLastError() );

   CUDA( cudaMemcpy( grad, run->grad, sizeof( float ) * run->np, cudaMemcpyDeviceToHost ) );
   CUDA( cudaMemcpy( run->hostLoss, run->loss, sizeof( float ) * rows, cudaMemcpyDeviceToHost ) );

   /* As in the library: the loss of a window is the mean over its places. */
   for( int b = 0; b < batch; ++b )
   {
      double window = 0;

      for( int t = 0; t < L; ++t )
         window += run->hostLoss[ b * L + t ];
      loss += window / L;
   }

   return loss;
}

/* ---------------------------------------------------------------------------------------------
   Start, check and end
   --------------------------------------------------------------------------------------------- */

extern "C" void *bn_cuda_new( const bn_lm *lm, int L, int batch, double drop )
{
   cudaRun       *run;
   cudaDeviceProp card;
   bn_rnn         net = { lm->H, lm->D, lm->groups, lm->limit, lm->reach };
   int           *rowAt, *rowFar, *owner;
   int            count = 0;

   if( sizeof( real ) != sizeof( float ) )
   {
      printf( "CUDA needs the library built with REAL=float, as make cuda does\n" );
      return NULL;
   }
   if( lm->head < 1 || lm->lnorm || drop > 0 )
   {
      printf( "CUDA can so far train only r1 with a middle layer of the readout, without r1n and without dropout\n" );
      return NULL;
   }
   if( cudaGetDeviceCount( &count ) != cudaSuccess || count < 1 )
   {
      printf( "No graphics card with CUDA was found\n" );
      return NULL;
   }

   run = ( cudaRun * ) bn_alloc( 1, sizeof( cudaRun ) );
   run->H = lm->H;
   run->D = lm->D;
   run->V = lm->V;
   run->G = lm->groups;
   run->m = lm->H / lm->groups;
   run->head = lm->head;
   run->reach = lm->reach;
   run->L = L;
   run->batch = batch;
   run->rows = L * batch;
   run->crossSize = run->m * run->m * readsBefore( run->reach, run->G );

   run->W = 0;
   run->C = ( size_t ) run->H * run->m;
   run->U = run->C + run->crossSize;
   run->b = run->U + ( size_t ) run->H * run->D;
   run->Vg = run->b + run->H;
   run->c = run->Vg + ( size_t ) run->G * run->D;
   run->table = run->c + run->G;
   run->A = run->table + ( size_t ) run->V * run->D;
   run->a = run->A + ( size_t ) run->head * run->H;
   run->O = run->a + run->head;
   run->o = run->O + ( size_t ) run->V * run->head;
   run->np = run->o + run->V;

   /* The places have to be the same as in the library. */
   if( run->np != ( size_t ) bn_lm_size( lm ) || run->C != ( size_t ) bn_rnn_cross_at( &net ) ||
       run->crossSize != bn_rnn_cross_size( &net ) || run->table != ( size_t ) bn_rnn_size( &net ) )
   {
      printf( "CUDA: the places of the parameters differ from the library\n" );
      free( run );
      return NULL;
   }

   rowAt = ( int * ) bn_alloc( run->H, sizeof( int ) );
   rowFar = ( int * ) bn_alloc( run->H, sizeof( int ) );
   owner = ( int * ) bn_alloc( run->crossSize + 1, sizeof( int ) );
   for( int i = 0; i < run->H; ++i )
   {
      int blk = i / run->m;

      rowFar[ i ] = reads( run->reach, blk ) * run->m;
      rowAt[ i ] = run->m * run->m * readsBefore( run->reach, blk ) + ( i % run->m ) * rowFar[ i ];
      for( int j = 0; j < rowFar[ i ]; ++j )
         owner[ rowAt[ i ] + j ] = i;
   }

   CUDA( cudaGetDeviceProperties( &card, 0 ) );
   BLAS( cublasCreate( &run->blas ) );
   run->hostTok = ( int * ) bn_alloc( ( size_t ) batch * ( L + 1 ), sizeof( int ) );
   run->hostLoss = ( float * ) bn_alloc( run->rows, sizeof( float ) );
   run->p = cardFloats( run->np );
   run->grad = cardFloats( run->np );
   run->tok = cardInts( ( size_t ) batch * ( L + 1 ) );
   run->rowAt = cardInts( run->H );
   run->rowFar = cardInts( run->H );
   run->owner = cardInts( run->crossSize + 1 );
   CUDA( cudaMemcpy( run->rowAt, rowAt, sizeof( int ) * run->H, cudaMemcpyHostToDevice ) );
   CUDA( cudaMemcpy( run->rowFar, rowFar, sizeof( int ) * run->H, cudaMemcpyHostToDevice ) );
   CUDA( cudaMemcpy( run->owner, owner, sizeof( int ) * ( run->crossSize + 1 ), cudaMemcpyHostToDevice ) );
   free( rowAt );
   free( rowFar );
   free( owner );

   run->x = cardFloats( ( size_t ) run->rows * run->D );
   run->ux = cardFloats( ( size_t ) run->rows * run->H );
   run->vx = cardFloats( ( size_t ) run->rows * run->G );
   run->h = cardFloats( ( size_t ) batch * ( L + 1 ) * run->H );
   run->cand = cardFloats( ( size_t ) run->rows * run->H );
   run->gate = cardFloats( ( size_t ) run->rows * run->H );
   run->hs = cardFloats( ( size_t ) run->rows * run->H );
   run->z = cardFloats( ( size_t ) run->rows * run->head );
   run->lg = cardFloats( ( size_t ) run->rows * run->V );
   run->loss = cardFloats( run->rows );
   run->dz = cardFloats( ( size_t ) run->rows * run->head );
   run->gh = cardFloats( ( size_t ) run->rows * run->H );
   run->g = cardFloats( ( size_t ) batch * run->H );
   run->gf = cardFloats( ( size_t ) batch * run->H );
   run->ds = cardFloats( ( size_t ) run->rows * run->H );
   run->dag = cardFloats( ( size_t ) run->rows * run->G );
   run->gx = cardFloats( ( size_t ) run->rows * run->D );

   printf( "CUDA on %s, %.1f GB, the numbers float\n", card.name, card.totalGlobalMem / 1e9 );

   return run;
}

/* The windows of the check do not come from the rng of training, so training
 * goes on as if there were no check.
 */
extern "C" int bn_cuda_check( void *cargo, const bn_lm *lm, const real *p, const bn_token *ids, long count )
{
   cudaRun   *run = ( cudaRun * ) cargo;
   bn_lm_run *cpu = bn_lm_run_new( lm, run->L );
   long      *at = ( long * ) bn_alloc( run->batch, sizeof( long ) );
   real      *card = ( real * ) bn_alloc( run->np, sizeof( real ) );
   real      *proc = ( real * ) bn_alloc( run->np, sizeof( real ) );
   double     lossCard, lossProc = 0, diff = 0, size = 0, most = 0;
   int        ok;

   for( int b = 0; b < run->batch; ++b )
      at[ b ] = ( long )( ( double ) b * ( count - run->L - 1 ) / run->batch );

   lossCard = bn_cuda_batch( run, p, ids, at, run->batch, run->L, card );
   for( int b = 0; b < run->batch; ++b )
      lossProc += bn_lm_loss( cpu, p, ids + at[ b ], run->L, proc );

   for( size_t i = 0; i < run->np; ++i )
   {
      double d = ( double ) card[ i ] - proc[ i ];

      diff += d * d;
      size += ( double ) proc[ i ] * proc[ i ];
      if( fabs( d ) > most )
         most = fabs( d );
   }
   diff = sqrt( diff / IIF( size > 0, size, 1 ) );
   ok = diff <= CHECK_MOST;

   printf( "Check of %d windows against the processor: loss %.6f and %.6f nats, gradients differ by %.2e of their "
           "norm, at most %.2e%s\n",
           run->batch, lossCard / run->batch, lossProc / run->batch, diff, most, IIF( ok, "", ", TOO MUCH" ) );

   bn_lm_run_free( cpu );
   free( at );
   free( card );
   free( proc );

   return ok;
}

extern "C" void bn_cuda_free( void *cargo )
{
   cudaRun *run = ( cudaRun * ) cargo;

   if( run == NULL )
      return;

   float *cards[] = { run->p,  run->grad, run->x,  run->ux,   run->vx, run->h,  run->cand, run->gate,
                      run->hs, run->z,    run->lg, run->loss, run->dz, run->gh, run->g,    run->gf,
                      run->ds, run->dag,  run->gx };

   for( size_t i = 0; i < sizeof( cards ) / sizeof( cards[ 0 ] ); ++i )
      cudaFree( cards[ i ] );
   cudaFree( run->tok );
   cudaFree( run->rowAt );
   cudaFree( run->rowFar );
   cudaFree( run->owner );
   cublasDestroy( run->blas );
   free( run->hostTok );
   free( run->hostLoss );
   free( run );
}
