/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-train.cu
 *
 */

/* One step of training computed on a graphics card with CUDA. tools/lm-train.c
 * built with BN_CUDA hands the windows of a step over here through
 * bn_lm_trainer_batch and the rest of the step, which is the clipping, the
 * decay, Adam and the limit, through bn_lm_trainer_update. The parameters, the
 * gradient and the moments of Adam then stay on the card between the steps and
 * come back to the processor only to be saved, see bn_cuda_own. Reading the
 * text, drawing the windows and saving are done by the library on the
 * processor as before. The numbers are float, so the library has to be built
 * with REAL=float, which make cuda does.
 *
 * The formulas are those of bn_lm_loss in src/language.c and of
 * bn_rnn_forward and bn_rnn_backward in src/recurrent.c, with or without the
 * middle layer of the readout and LayerNorm, with several layers, the tied
 * table, the warm-up and dropout.
 * The library adds some of the sums in double and here all sums are float, so
 * the results differ in the last digits. Atomic operations are not used, so the
 * same run gives the same numbers every time.
 *
 * With dropout the numbers to switch off are drawn on the processor by
 * bn_lm_keep with the seeds of bn_lm_drop_seed and sent to the card in every
 * step, so a window loses the same numbers as in training on the processor.
 * They work at the input of the network and at the output of the middle layer
 * of the readout, in the window alone and not in its warm-up.
 *
 * With a warm-up of W tokens every window first reads the W tokens before it
 * with the same kernels of the state, as a window of W places without the
 * readout, and starts from the state they leave, as bn_lm_loss_warm does.
 * Nothing goes back through the warm-up. A window near the beginning of the
 * text has only w < W tokens before it. Its warm-up then starts W - w places
 * later, and until then its states are kept at zero, so it reads exactly its w
 * tokens from a zero state.
 *
 * A window is a row block of L rows, and row r = b L + t belongs to the place t
 * of window b. The matrix products go through cuBLAS.
 *
 * A text is also scored here, in bn_cuda_bits, with the same forward pass.
 * tools/lm-eval.c built with BN_CUDA uses it, which gives bin/lm-eval-cuda.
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

#define THREADS     256
#define CHECK_MOST  1e-3   /* largest relative difference of the gradients in the check */
#define NORM_EPS    1e-5f  /* added to the variance in the norm before the output table, as in src/language.c */
#define POWER_STEPS 100    /* steps of the power method each time the limit is applied, as in src/recurrent.c */
#define CHECK_LIMIT 0.01   /* limit in the check of the step, so small that every block W_j is made smaller */
#define STEP_MOST   1e-4   /* largest relative difference of the parameters in the check of the step */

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

#define MAX_LAYERS 64                    /* the largest number of layers, as in src/language.c */

/* One layer of the state. The first reads the D numbers of a token and a layer
 * above it H numbers, the sum of the states of the layers below it after its
 * norm.
 */
typedef struct
{
   int     X;                    /* numbers read in one place */
   size_t  W, C, U, b, Vg, c;    /* places in the buffer of the parameters, as in the library */
   size_t  nw, nb;               /* the weights and the biases of the norm of a layer above the first */
   /* The buffers of the forward pass have room for the longer of the window
    * and the warm-up, which uses them first.
    */
   float  *ux;         /* U x + b, rows x H */
   float  *vx;         /* V x + c, the arguments of the gates, rows x G */
   float  *h;          /* states, batch x ( L + 1 ) x H, h[ b ][ 0 ] is the start of the window */
   float  *cand;       /* tanh( ... ), rows x H */
   float  *gate;       /* rows x H */
   float  *hs;         /* the state after every token, rows x H */
   float  *ds;         /* dL/d( argument of tanh ), rows x H */
   float  *dag;        /* dL/d( argument of the gate ), rows x G */
   float  *gin;        /* dL/d of the input, rows x X */
   float  *sum;        /* the sum of the states of the layers 0 .. k, rows x H, and for the first its hs */
   float  *fed;        /* the input of a layer above the first after its norm, rows x H */
   float  *mean;       /* the mean before this norm, rows */
   float  *rstd;       /* 1 / deviation, rows */
   float  *h0;         /* with the warm-up, the state the window starts from, batch x H */
} cudaLayer;

typedef struct
{
   int            H, D, V, m, G, head, lnorm, reach, L, batch, rows, crossSize;
   int            layers, tied;
   int            warm;      /* tokens of the warm-up before every window, 0 means none */
   int            most;      /* places of the longer of the window and the warm-up, for the buffers of the state */
   int            width;     /* columns of the matrix of the scores: head, or H without the middle layer */
   size_t         np;
   /* Places of the parts in the buffer of the parameters, as in the library.
    * The weights and the biases of the norm are nw and nb. S is the matrix of
    * the scores, which is O or with a tied table the table of tokens.
    */
   size_t         table, A, a, O, o, S, nw, nb;
   cublasHandle_t blas;
   int           *hostTok;   /* batch x ( L + 1 ) */
   float         *hostLoss;  /* rows */
   int           *hostWarm;  /* tokens of the warm-ups, batch x warm */
   int           *hostStart; /* the place where the warm-up of a window starts, batch */
   long          *hostAt;    /* the starts of the windows in the text, batch */
   /* On the card. */
   float         *p, *grad;
   int           *tok;       /* tokens of the windows, batch x ( L + 1 ) */
   int           *wtok;      /* tokens of the warm-ups, batch x warm */
   int           *start;     /* the place where the warm-up of a window starts, batch */
   int           *rowAt;     /* start of the row of neuron i among the weights C, H */
   int           *rowFar;    /* neurons of the earlier groups read by neuron i, H */
   int           *owner;     /* neuron of every weight C, crossSize */
   float         *x;         /* inputs, most places of every window x D */
   cudaLayer      layer[ MAX_LAYERS ];
   const float   *top;       /* what the readout reads: the sum of the states of all layers, rows x H */
   float         *z;         /* middle layer of the readout, rows x head */
   float         *u;         /* with the norm, its outputs, read by O, rows x head */
   float         *mean;      /* mean of the row of z before the norm, rows */
   float         *rstd;      /* 1 / deviation, rows */
   float         *lg;        /* scores, then dL/dscores, rows x V */
   float         *loss;      /* -ln prob of the right token, rows */
   float         *dz;        /* rows x head */
   float         *gh;        /* dL/d of what the readout reads, rows x H, the sum of the layers */
   float         *g;         /* dL/dh_{t+1} carried back, batch x H */
   float         *gf;        /* g with the readout added, batch x H */
   float         *tmpH;      /* rows x H */
   /* Dropout, see sendKeep. */
   double         drop;      /* part of the numbers to switch off, 0 means no dropout */
   long           step;      /* steps done so far, from which the seeds of the windows are made */
   int            dropping;  /* 1 only inside bn_cuda_batch when drop > 0 */
   real          *hostKeepX; /* rows x D, every number is 0 or 1 / ( 1 - drop ) */
   real          *hostKeepZ; /* rows x head */
   float         *keepX;     /* the same on the card */
   float         *keepZ;
   float         *zd;        /* outputs of the middle layer after dropout, rows x head */
   /* The rest of the step on the card, see bn_cuda_own. */
   bn_lm          lm;
   bn_lm_setup    setup;
   int            own;       /* 1 when the parameters and the moments of Adam stay on the card */
   int            held;      /* 1 when the parameters on the card are those of training */
   bn_adam       *adam;      /* of the trainer, known from the first step on the card */
   float         *am, *av;   /* moments of Adam, np numbers each */
   float         *pv, *pu, *pw;   /* vectors of the power method, G x m numbers each */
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

/* A buffer for no numbers still gets room for one, so its address is never
 * empty.
 */
static float *cardFloats( size_t n )
{
   float *a;

   if( n == 0 )
      n = 1;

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

/* out[ j ] = sum of the column j of A[ rows x cols ], the rows added in order.
 * With add = 1 the sum is added to out[ j ].
 */
__global__ void columnSums( const float *A, int rows, int cols, float *out, int add )
{
   int   j = blockIdx.x * blockDim.x + threadIdx.x;
   float s = 0;

   if( j >= cols )
      return;

   for( int r = 0; r < rows; ++r )
      s += A[ ( size_t ) r * cols + j ];

   out[ j ] = IIF( add, out[ j ] + s, s );
}

/* The numbers of the tokens, multiplied by scale, which is sqrt( D ) with a
 * tied table and 1 without it. The tokens of window b lie from tok[ b stride ]
 * on.
 */
__global__ void embed( float *x, const float *table, const int *tok, int L, int stride, int D, int rows,
                       float scale )
{
   size_t n = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;
   int    r, b, t, k;

   if( n >= ( size_t ) rows * D )
      return;

   r = ( int )( n / D );
   k = ( int )( n % D );
   b = r / L;
   t = r % L;
   x[ n ] = scale * table[ ( size_t ) tok[ b * stride + t ] * D + k ];
}

/* One step of the state for all windows, the place t. With start, which is
 * given in the warm-up, the state of window b stays zero before the place
 * start[ b ].
 */
__global__ void stepForward( const float *W, const float *C, const int *rowAt, const int *rowFar, const float *ux,
                             const float *vx, float *h, float *cand, float *gate, int t, int L, int H, int m, int G,
                             int batch, const int *start )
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
   if( start && t < start[ b ] )
   {
      hp[ H + i ] = 0;
      return;
   }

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

/* The norm before the output table, one thread for every row: sets
 * u = w ( x - m ) / s + b for the n numbers x of the row and leaves m in mean
 * and 1 / s in rstd, as normForward in src/language.c.
 */
__global__ void normRows( const float *z, const float *w, const float *bias, float *u, float *mean, float *rstd,
                          int rows, int n )
{
   int          r = blockIdx.x * blockDim.x + threadIdx.x;
   const float *x;
   float       *out;
   float        m = 0;
   float        v = 0;
   float        rs;

   if( r >= rows )
      return;

   x = z + ( size_t ) r * n;
   out = u + ( size_t ) r * n;

   for( int i = 0; i < n; ++i )
      m += x[ i ];

   m /= n;
   for( int i = 0; i < n; ++i )
      v += ( x[ i ] - m ) * ( x[ i ] - m );

   v /= n;
   rs = 1 / sqrtf( v + NORM_EPS );

   for( int i = 0; i < n; ++i )
      out[ i ] = ( x[ i ] - m ) * rs * w[ i ] + bias[ i ];

   mean[ r ] = m;
   rstd[ r ] = rs;
}

/* Back through the norm, one thread for every row, as normBackward in
 * src/language.c. Here du = dL/du of the row. It is replaced by dL/dx, which is
 *
 *    dx = r ( g - mean( g ) - y mean( g y ) ),   y = ( x - m ) r,   g = w du
 *
 * and yd gets y du, whose sums over the rows are the gradient of w.
 */
__global__ void normBack( const float *z, const float *w, const float *mean, const float *rstd, float *du, float *yd,
                          int rows, int n )
{
   int          r = blockIdx.x * blockDim.x + threadIdx.x;
   const float *x;
   float       *d;
   float       *out;
   float        m, rs;
   float        gMean = 0;
   float        gyMean = 0;

   if( r >= rows )
      return;

   x   = z + ( size_t ) r * n;
   d   = du + ( size_t ) r * n;
   out = yd + ( size_t ) r * n;
   m   = mean[ r ];
   rs  = rstd[ r ];

   for( int i = 0; i < n; ++i )
   {
      float y = ( x[ i ] - m ) * rs;
      float g = w[ i ] * d[ i ];

      gMean  += g;
      gyMean += g * y;
   }
   gMean /= n;
   gyMean /= n;

   for( int i = 0; i < n; ++i )
   {
      float y = ( x[ i ] - m ) * rs;
      float one = d[ i ];

      out[ i ] = y * one;
      d[ i ] = rs * ( w[ i ] * one - gMean - y * gyMean );
   }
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

/* out = a + b and a += b for n numbers. */
__global__ void addAll( float *out, const float *a, const float *b, size_t n )
{
   size_t k = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( k < n )
      out[ k ] = a[ k ] + b[ k ];
}

__global__ void addTo( float *a, const float *b, size_t n )
{
   size_t k = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( k < n )
      a[ k ] += b[ k ];
}

/* out = a b for n numbers, one by one, as dropout multiplies. out can be a. */
__global__ void mulAll( float *out, const float *a, const float *b, size_t n )
{
   size_t k = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( k < n )
      out[ k ] = a[ k ] * b[ k ];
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

/* dTable[ v ][ k ] += scale times the sum of dL/dx over the places that read
 * token v, in the order of the rows. With a tied table the gradient of the
 * scores is already there, and scale is sqrt( D ). Without it the gradient is
 * zero before and scale is 1.
 */
__global__ void gradTable( float *dTable, const float *gx, const int *tok, int L, int D, int V, int rows,
                           float scale )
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
   dTable[ n ] += scale * s;
}

/* ---------------------------------------------------------------------------------------------
   The windows of one step
   --------------------------------------------------------------------------------------------- */

/* The states of layer k for all windows of L places from its inputs
 * in[ batch L x X ]: U x + b and V x + c for all places at once, then the steps
 * of the state one after another. The state starts from h0 of the layer when
 * carried is 1, and from zeros otherwise. start is given in the warm-up.
 */
static void layerForward( cudaRun *run, int k, const float *in, int L, const int *start, int carried )
{
   cudaLayer *ly = &run->layer[ k ];
   int        H = run->H, G = run->G, X = ly->X, batch = run->batch, rows = batch * L;

   CUDA( cudaMemset( ly->h, 0, sizeof( float ) * batch * ( L + 1 ) * H ) );
   if( carried )
      CUDA( cudaMemcpy2D( ly->h, sizeof( float ) * ( L + 1 ) * H, ly->h0, sizeof( float ) * H, sizeof( float ) * H,
                          batch, cudaMemcpyDeviceToDevice ) );

   fillRows<<<blocks( ( size_t ) rows * H ), THREADS>>>( ly->ux, run->p + ly->b, rows, H );
   gemm( run, 0, 1, rows, H, X, in, X, run->p + ly->U, X, 1, ly->ux, H );
   fillRows<<<blocks( ( size_t ) rows * G ), THREADS>>>( ly->vx, run->p + ly->c, rows, G );
   gemm( run, 0, 1, rows, G, X, in, X, run->p + ly->Vg, X, 1, ly->vx, G );

   for( int t = 0; t < L; ++t )
      stepForward<<<blocks( ( size_t ) batch * H ), THREADS>>>( run->p + ly->W, run->p + ly->C, run->rowAt,
                                                                run->rowFar, ly->ux, ly->vx, ly->h, ly->cand,
                                                                ly->gate, t, L, H, run->m, G, batch, start );

   CUDA( cudaMemcpy2D( ly->hs, sizeof( float ) * L * H, ly->h + H, sizeof( float ) * ( L + 1 ) * H,
                       sizeof( float ) * L * H, batch, cudaMemcpyDeviceToDevice ) );
}

/* The states of all layers for windows of L places whose tokens lie from
 * tok[ b stride ] on: the inputs and the layers one above another. run->top is
 * then what the readout reads in every place. start and carried go to
 * layerForward. With keep[ rows x D ], which is given with dropout, the inputs
 * are multiplied by it before the network reads them.
 */
static void statesForward( cudaRun *run, int L, const int *tok, int stride, const int *start, int carried,
                           const float *keep )
{
   int H = run->H, D = run->D, rows = run->batch * L;
   int last = run->layers - 1;

   embed<<<blocks( ( size_t ) rows * D ), THREADS>>>( run->x, run->p + run->table, tok, L, stride, D, rows,
                                                      IIF( run->tied, sqrtf( ( float ) D ), 1.0f ) );
   if( keep )
      mulAll<<<blocks( ( size_t ) rows * D ), THREADS>>>( run->x, run->x, keep, ( size_t ) rows * D );
   layerForward( run, 0, run->x, L, start, carried );
   for( int k = 1; k <= last; ++k )
   {
      cudaLayer *ly = &run->layer[ k ];
      cudaLayer *below = &run->layer[ k - 1 ];

      /* The layer reads the sum of the layers below it after its norm, and its
       * own states are added to the sum.
       */
      normRows<<<blocks( rows ), THREADS>>>( below->sum, run->p + ly->nw, run->p + ly->nb, ly->fed, ly->mean,
                                             ly->rstd, rows, H );
      layerForward( run, k, ly->fed, L, start, carried );
      addAll<<<blocks( ( size_t ) rows * H ), THREADS>>>( ly->sum, below->sum, ly->hs, ( size_t ) rows * H );
   }
   run->top = run->layer[ last ].sum;
}

/* The forward pass for the windows whose tokens are in run->tok, with the
 * parameters in run->p: with the warm-up first its states, whose last ones
 * become the start of the window, then the states of the window and the
 * readout for all places. The loss of every place is left in run->loss and
 * dL/dscores in run->lg.
 */
static void forward( cudaRun *run )
{
   int          H = run->H, V = run->V, head = run->head, rows = run->rows;
   int          L = run->L, W = run->warm, batch = run->batch;
   const float *read;             /* what the matrix of the scores reads: the state, the middle layer or the norm */

   if( W > 0 )
   {
      statesForward( run, W, run->wtok, W, run->start, 0, NULL );
      for( int k = 0; k < run->layers; ++k )
         CUDA( cudaMemcpy2D( run->layer[ k ].h0, sizeof( float ) * H, run->layer[ k ].hs + ( size_t )( W - 1 ) * H,
                             sizeof( float ) * W * H, sizeof( float ) * H, batch, cudaMemcpyDeviceToDevice ) );
   }
   statesForward( run, L, run->tok, L + 1, NULL, W > 0, IIF( run->dropping, run->keepX, NULL ) );
   read = run->top;

   if( head > 0 )
   {
      fillRows<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->z, run->p + run->a, rows, head );
      gemm( run, 0, 1, rows, head, H, run->top, H, run->p + run->A, H, 1, run->z, head );
      tanhAll<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->z, ( size_t ) rows * head );
      read = run->z;
      /* With dropout the norm or the matrix of the scores reads z with some of
       * its numbers switched off.
       */
      if( run->dropping )
      {
         mulAll<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->zd, run->z, run->keepZ, ( size_t ) rows * head );
         read = run->zd;
      }
      if( run->lnorm )
      {
         normRows<<<blocks( rows ), THREADS>>>( read, run->p + run->nw, run->p + run->nb, run->u, run->mean,
                                                run->rstd, rows, head );
         read = run->u;
      }
   }

   fillRows<<<blocks( ( size_t ) rows * V ), THREADS>>>( run->lg, run->p + run->o, rows, V );
   gemm( run, 0, 1, rows, V, run->width, read, run->width, run->p + run->S, run->width, 1, run->lg, V );
   softmaxRows<<<rows, THREADS>>>( run->lg, run->loss, run->tok, L, V );
}

/* Back through layer k, from the last place to the first. gh[ rows x H ] is
 * dL/dh of the layer in every place and in[ rows x X ] is what it has read.
 * The gradients of its weights are set, and dL/d of its input is left in gin
 * of the layer.
 */
static void layerBackward( cudaRun *run, int k, const float *in, const float *gh )
{
   cudaLayer *ly = &run->layer[ k ];
   int        H = run->H, G = run->G, X = ly->X, rows = run->rows, L = run->L, batch = run->batch;

   CUDA( cudaMemset( run->g, 0, sizeof( float ) * batch * H ) );
   for( int t = L - 1; t >= 0; --t )
   {
      stepBackA<<<blocks( ( size_t ) batch * H ), THREADS>>>( run->g, gh, ly->cand, ly->gate, run->gf, ly->ds, t, L, H,
                                                              batch );
      stepBackB<<<blocks( ( size_t ) batch * H ), THREADS>>>( run->p + ly->W, run->p + ly->C, run->rowAt, run->rowFar,
                                                              ly->h, ly->cand, ly->gate, run->gf, ly->ds, run->g,
                                                              ly->dag, t, L, H, run->m, G, run->reach, batch );
   }

   columnSums<<<blocks( H ), THREADS>>>( ly->ds, rows, H, run->grad + ly->b, 0 );
   gemm( run, 1, 0, H, X, rows, ly->ds, H, in, X, 0, run->grad + ly->U, X );
   columnSums<<<blocks( G ), THREADS>>>( ly->dag, rows, G, run->grad + ly->c, 0 );
   gemm( run, 1, 0, G, X, rows, ly->dag, G, in, X, 0, run->grad + ly->Vg, X );
   gradW<<<blocks( ( size_t ) H * run->m ), THREADS>>>( run->grad + ly->W, ly->ds, ly->h, L, H, run->m, batch );
   if( run->crossSize > 0 )
      gradC<<<blocks( run->crossSize ), THREADS>>>( run->grad + ly->C, ly->ds, ly->h, run->owner, run->rowAt,
                                                    run->rowFar, L, H, run->m, run->crossSize, batch );
   gemm( run, 0, 0, rows, X, H, ly->ds, H, run->p + ly->U, X, 0, ly->gin, X );
   gemm( run, 0, 0, rows, X, G, ly->dag, G, run->p + ly->Vg, X, 1, ly->gin, X );
}

/* The tokens of the warm-ups of the windows that start at at[ b ], as
 * windowLoss and bn_lm_bits_warm in src/language.c take them: the warm tokens
 * right before a window, and fewer near the beginning of the text. They are put
 * at the end of the warm-up, which starts later by as many places as tokens are
 * missing. They all lie before the start of a window, so a window has to start
 * inside the text.
 */
static void sendWarm( cudaRun *run, const bn_token *ids, const long *at )
{
   int W = run->warm;

   for( int b = 0; b < run->batch; ++b )
   {
      int w = IIF( at[ b ] < W, ( int ) at[ b ], W );

      run->hostStart[ b ] = W - w;
      for( int t = 0; t < W; ++t )
      {
         run->hostWarm[ b * W + t ] = IIF( t >= W - w, ( int ) ids[ at[ b ] - W + t ], 0 );
      }
   }
   CUDA( cudaMemcpy( run->wtok, run->hostWarm, sizeof( int ) * run->batch * W, cudaMemcpyHostToDevice ) );
   CUDA( cudaMemcpy( run->start, run->hostStart, sizeof( int ) * run->batch, cudaMemcpyHostToDevice ) );
}

/* The numbers of the dropout of the windows that start at at[ b ]. They are
 * drawn here, on the processor, by the library and with the seeds of its
 * trainer, so window b of this step loses the same numbers as in training on
 * the processor. A window is a block of L rows, so its numbers lie one after
 * another as the library keeps them.
 */
static void sendKeep( cudaRun *run, const long *at )
{
   size_t nx = ( size_t ) run->L * run->D;
   size_t nz = ( size_t ) run->L * run->head;

   for( int b = 0; b < run->batch; ++b )
      bn_lm_keep( &run->lm, run->drop, bn_lm_drop_seed( run->step, at[ b ], b ), run->L, run->hostKeepX + b * nx,
                  run->hostKeepZ + b * nz );

   CUDA( cudaMemcpy( run->keepX, run->hostKeepX, sizeof( float ) * run->batch * nx, cudaMemcpyHostToDevice ) );
   if( nz > 0 )
      CUDA( cudaMemcpy( run->keepZ, run->hostKeepZ, sizeof( float ) * run->batch * nz, cudaMemcpyHostToDevice ) );
}

extern "C" double bn_cuda_batch( void *cargo, const real *p, const bn_token *ids, const long *at, int batch, int L,
                                 real *grad )
{
   cudaRun *run = ( cudaRun * ) cargo;
   int      H = run->H, D = run->D, V = run->V, head = run->head, rows = run->rows;
   int      last = run->layers - 1;
   double   loss = 0;

   if( batch != run->batch || L != run->L )
      return -1;

   for( int b = 0; b < batch; ++b )
   {
      for( int t = 0; t <= L; ++t )
         run->hostTok[ b * ( L + 1 ) + t ] = ids[ at[ b ] + t ];
   }
   CUDA( cudaMemcpy( run->tok, run->hostTok, sizeof( int ) * batch * ( L + 1 ), cudaMemcpyHostToDevice ) );
   if( run->warm > 0 )
      sendWarm( run, ids, at );
   /* Dropout works only here, so bn_cuda_bits always uses the whole model. */
   run->dropping = run->drop > 0;
   if( run->dropping )
      sendKeep( run, at );
   /* With bn_cuda_own the parameters are sent once and then stay on the card. */
   if( !run->own || !run->held )
   {
      CUDA( cudaMemcpy( run->p, p, sizeof( float ) * run->np, cudaMemcpyHostToDevice ) );
      run->held = run->own;
   }
   CUDA( cudaMemset( run->grad, 0, sizeof( float ) * run->np ) );

   forward( run );

   /* Back through the readout. With the norm O has read u, and dL/du goes back
    * through the norm before tanh. Without the middle layer O has read the state.
    * With a tied table the gradient of the scores goes to the table, where
    * gradTable adds the rest at the end. With dropout the norm or O has read z
    * after it, and dL/dz comes back only through the numbers that stayed.
    */
   if( head > 0 )
   {
      const float *kept = IIF( run->dropping, run->zd, run->z );   /* z as the norm or O has read it */
      const float *seen = IIF( run->lnorm, ( const float * ) run->u, kept );

      gemm( run, 1, 0, V, head, rows, run->lg, V, seen, head, 0, run->grad + run->S, head );
      columnSums<<<blocks( V ), THREADS>>>( run->lg, rows, V, run->grad + run->o, 0 );
      gemm( run, 0, 0, rows, head, V, run->lg, V, run->p + run->S, head, 0, run->dz, head );
      if( run->lnorm )
      {
         columnSums<<<blocks( head ), THREADS>>>( run->dz, rows, head, run->grad + run->nb, 0 );
         normBack<<<blocks( rows ), THREADS>>>( kept, run->p + run->nw, run->mean, run->rstd, run->dz, run->u, rows,
                                                head );
         columnSums<<<blocks( head ), THREADS>>>( run->u, rows, head, run->grad + run->nw, 0 );
      }
      if( run->dropping )
         mulAll<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->dz, run->dz, run->keepZ, ( size_t ) rows * head );

      throughTanh<<<blocks( ( size_t ) rows * head ), THREADS>>>( run->dz, run->z, ( size_t ) rows * head );
      columnSums<<<blocks( head ), THREADS>>>( run->dz, rows, head, run->grad + run->a, 0 );
      gemm( run, 1, 0, head, H, rows, run->dz, head, run->top, H, 0, run->grad + run->A, H );
      gemm( run, 0, 0, rows, H, head, run->dz, head, run->p + run->A, H, 0, run->gh, H );
   }
   else
   {
      gemm( run, 1, 0, V, H, rows, run->lg, V, run->top, H, 0, run->grad + run->O, H );
      columnSums<<<blocks( V ), THREADS>>>( run->lg, rows, V, run->grad + run->o, 0 );
      gemm( run, 0, 0, rows, H, V, run->lg, V, run->p + run->O, H, 0, run->gh, H );
   }

   /* Back through the layers, from the last one down. The state of a layer
    * gets the same dL/d as the sum of the layers, which is kept in run->gh, and
    * the sum of the layers below gets in addition what comes back through the
    * norm of the layer, as backwardSkip in src/language.c.
    */
   for( int k = last; k > 0; --k )
   {
      cudaLayer *ly = &run->layer[ k ];

      layerBackward( run, k, ly->fed, run->gh );
      columnSums<<<blocks( H ), THREADS>>>( ly->gin, rows, H, run->grad + ly->nb, 0 );
      normBack<<<blocks( rows ), THREADS>>>( run->layer[ k - 1 ].sum, run->p + ly->nw, ly->mean, ly->rstd, ly->gin,
                                             run->tmpH, rows, H );
      columnSums<<<blocks( H ), THREADS>>>( run->tmpH, rows, H, run->grad + ly->nw, 0 );
      addTo<<<blocks( ( size_t ) rows * H ), THREADS>>>( run->gh, ly->gin, ( size_t ) rows * H );
   }
   layerBackward( run, 0, run->x, run->gh );

   /* The gradient of the table of tokens. With dropout the table was read
    * through the numbers of keepX.
    */
   if( run->dropping )
      mulAll<<<blocks( ( size_t ) rows * D ), THREADS>>>( run->layer[ 0 ].gin, run->layer[ 0 ].gin, run->keepX,
                                                          ( size_t ) rows * D );

   gradTable<<<blocks( ( size_t ) V * D ), THREADS>>>( run->grad + run->table, run->layer[ 0 ].gin, run->tok, L, D, V,
                                                       rows, IIF( run->tied, sqrtf( ( float ) D ), 1.0f ) );
   CUDA( cudaGetLastError() );

   /* With bn_cuda_own the gradient stays on the card for bn_cuda_update. */
   if( !run->own )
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

   /* The next call is the next step, whose windows draw other numbers. */
   run->dropping = 0;
   ++run->step;

   return loss;
}

/* The number of steps done before the next bn_cuda_batch. It is given when
 * training goes on from a file, because the dropout of a window is drawn from
 * the number of its step, as in the library.
 */
extern "C" void bn_cuda_steps( void *cargo, long done )
{
   ( ( cudaRun * ) cargo )->step = done;
}

/* ---------------------------------------------------------------------------------------------
   The rest of the step
   --------------------------------------------------------------------------------------------- */

/* Every number of a[ 0..n-1 ] is multiplied by keep, as in the decay of the library. */
__global__ void scaleAll( float *a, size_t n, double keep )
{
   size_t i = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( i < n )
      a[ i ] = ( float )( keep * a[ i ] );
}

/* One step of Adam as bn_adam_step. grad holds the sum of the gradients of the
 * windows, which is divided by batch and then multiplied by scale, the factor
 * of the clipping, as in bn_lm_trainer_step. c1 and c2 are 1 - 0.9^t and
 * 1 - 0.999^t, and keep is 1 - rate x decay, or 1 without the decay. As in the
 * library the numbers are computed in double and kept in float.
 */
__global__ void adamStep( float *p, float *m, float *v, const float *grad, size_t n, int batch, float scale,
                          double rate, double c1, double c2, double keep )
{
   size_t i = ( size_t ) blockIdx.x * blockDim.x + threadIdx.x;

   if( i < n )
   {
      float g = grad[ i ] / batch;

      g *= scale;
      m[ i ] = ( float )( 0.9 * m[ i ] + ( 1 - 0.9 ) * g );
      v[ i ] = ( float )( 0.999 * v[ i ] + ( 1 - 0.999 ) * g * g );

      if( keep < 1 )
         p[ i ] = ( float )( keep * p[ i ] );

      p[ i ] -= ( float )( rate * ( m[ i ] / c1 ) / ( sqrt( v[ i ] / c2 ) + 1e-8 ) );
   }
}

/* The limit of the L2 norm of every block W_j as bn_rnn_clamp: the power method
 * on W_j^T W_j with the start and the number of steps of bn_opnorm, and then
 * the whole block is made smaller when its norm is above the limit. A thread
 * does one group, and v, u and w have m numbers for every group.
 */
__global__ void clampGroups( float *W, int G, int m, float limit, int steps, float *v, float *u, float *w )
{
   int j = blockIdx.x * blockDim.x + threadIdx.x;

   if( j < G )
   {
      float *A = W + ( size_t ) j * m * m;
      double s = 0;
      float  length;
      int    zero = 0;

      v += ( size_t ) j * m;
      u += ( size_t ) j * m;
      w += ( size_t ) j * m;

      for( int i = 0; i < m; ++i )
      {
         v[ i ] = ( float )( 1.0 + 0.01 * ( i % 7 ) );
         s += ( double ) v[ i ] * v[ i ];
      }

      length = ( float ) sqrt( s );
      for( int i = 0; i < m; ++i )
         v[ i ] /= length;

      /* After the loop u = A v, and its length is the estimate of the norm. */
      for( int k = 0; k <= steps && !zero; ++k )
      {
         for( int i = 0; i < m; ++i )
         {
            s = 0;
            for( int l = 0; l < m; ++l )
               s += ( double ) A[ i * m + l ] * v[ l ];
            u[ i ] = ( float ) s;
         }
         if( k == steps )
            break;

         for( int l = 0; l < m; ++l )
            w[ l ] = 0;
         for( int i = 0; i < m; ++i )
         {
            for( int l = 0; l < m; ++l )
               w[ l ] += A[ i * m + l ] * u[ i ];
         }

         s = 0;
         for( int l = 0; l < m; ++l )
            s += ( double ) w[ l ] * w[ l ];
         length = ( float ) sqrt( s );
         if( length == 0 )
            zero = 1;
         else
         {
            for( int l = 0; l < m; ++l )
               v[ l ] = w[ l ] / length;
         }
      }

      if( !zero )
      {
         s = 0;
         for( int i = 0; i < m; ++i )
            s += ( double ) u[ i ] * u[ i ];
         length = ( float ) sqrt( s );

         if( length > limit )
         {
            float scale = limit / length;

            for( int i = 0; i < m * m; ++i )
               A[ i ] *= scale;
         }
      }
   }
}

/* From now on the parameters and the moments of Adam stay on the card.
 * bn_cuda_batch sends the parameters only the first time and leaves the
 * gradient on the card, and bn_cuda_update, given to bn_lm_trainer_update, does
 * the rest of the step there. setup is that of the trainer. Before the model
 * or the state of training is saved, bn_cuda_fetch has to bring them back.
 */
extern "C" void bn_cuda_own( void *cargo, const bn_lm_setup *setup )
{
   cudaRun *run = ( cudaRun * ) cargo;

   run->setup = *setup;
   run->own = 1;
   run->held = 0;
   run->adam = NULL;
   if( run->am == NULL )
   {
      run->am = cardFloats( run->np );
      run->av = cardFloats( run->np );
      run->pv = cardFloats( ( size_t ) run->G * run->m );
      run->pu = cardFloats( ( size_t ) run->G * run->m );
      run->pw = cardFloats( ( size_t ) run->G * run->m );
   }
}

/* The rest of a step after bn_cuda_batch, in the order of bn_lm_trainer_step:
 * the mean over the batch, the clipping, the decay, Adam and the limit. The
 * norm of the gradient is added in float here and in double in the library.
 * In the last step the limit is applied exactly by the library, for which only
 * the blocks W_j go to the processor and back, and they lie first in p.
 */
extern "C" void bn_cuda_update( void *cargo, real *p, bn_adam *adam, double rate, int last )
{
   cudaRun           *run = ( cudaRun * ) cargo;
   const bn_lm_setup *setup = &run->setup;
   size_t             np = run->np;
   size_t             blocksW = ( size_t ) run->G * run->m * run->m;
   double             keep = 1;
   float              scale = 1;

   /* The moments go to the card once. After a break they are those of the file. */
   if( run->adam == NULL )
   {
      CUDA( cudaMemcpy( run->am, adam->m, sizeof( float ) * np, cudaMemcpyHostToDevice ) );
      CUDA( cudaMemcpy( run->av, adam->v, sizeof( float ) * np, cudaMemcpyHostToDevice ) );
      run->adam = adam;
   }

   if( setup->clip > 0 )
   {
      float size;

      BLAS( cublasSnrm2( run->blas, ( int ) np, run->grad, 1, &size ) );
      size /= setup->batch;
      if( size > ( float ) setup->clip )
         scale = ( float ) setup->clip / size;
   }

   if( setup->decay > 0 )
   {
      keep = 1 - rate * setup->decay;

      /* Only the matrices, which are the same parts as in decayMatrices of
       * src/language.c: in every layer W, the weights between the groups and
       * U, then V, then the table of tokens and A, then O, which a tied table
       * does not have.
       */
      if( setup->matrices )
      {
         for( int k = 0; k < run->layers; ++k )
         {
            const cudaLayer *ly = &run->layer[ k ];

            scaleAll<<<blocks( ly->b - ly->W ), THREADS>>>( run->p + ly->W, ly->b - ly->W, keep );
            scaleAll<<<blocks( ly->c - ly->Vg ), THREADS>>>( run->p + ly->Vg, ly->c - ly->Vg, keep );
         }
         scaleAll<<<blocks( run->a - run->table ), THREADS>>>( run->p + run->table, run->a - run->table, keep );
         if( run->o > run->O )
            scaleAll<<<blocks( run->o - run->O ), THREADS>>>( run->p + run->O, run->o - run->O, keep );
         keep = 1;
      }
   }

   ++adam->t;
   adamStep<<<blocks( np ), THREADS>>>( run->p, run->am, run->av, run->grad, np, setup->batch, scale, rate,
                                        1 - pow( 0.9, ( double ) adam->t ), 1 - pow( 0.999, ( double ) adam->t ),
                                        keep );

   /* The blocks W_j of every layer. In the last step only they go to the
    * processor and back.
    */
   if( run->lm.limit > 0 )
   {
      for( int k = 0; k < run->layers; ++k )
      {
         size_t at = run->layer[ k ].W;

         if( last )
            CUDA( cudaMemcpy( p + at, run->p + at, sizeof( float ) * blocksW, cudaMemcpyDeviceToHost ) );
         else
            clampGroups<<<blocks( run->G ), THREADS>>>( run->p + at, run->G, run->m, ( float ) run->lm.limit,
                                                        POWER_STEPS, run->pv, run->pu, run->pw );
      }
      if( last )
      {
         bn_lm_clamp_exact( &run->lm, p );
         for( int k = 0; k < run->layers; ++k )
         {
            size_t at = run->layer[ k ].W;

            CUDA( cudaMemcpy( run->p + at, p + at, sizeof( float ) * blocksW, cudaMemcpyHostToDevice ) );
         }
      }
   }
   CUDA( cudaGetLastError() );
}

/* Brings the parameters to p and the moments of Adam to the trainer. Before the
 * first step on the card there is nothing to bring.
 */
extern "C" void bn_cuda_fetch( void *cargo, real *p )
{
   cudaRun *run = ( cudaRun * ) cargo;

   if( run->own && run->adam )
   {
      CUDA( cudaMemcpy( p, run->p, sizeof( float ) * run->np, cudaMemcpyDeviceToHost ) );
      CUDA( cudaMemcpy( run->adam->m, run->am, sizeof( float ) * run->np, cudaMemcpyDeviceToHost ) );
      CUDA( cudaMemcpy( run->adam->v, run->av, sizeof( float ) * run->np, cudaMemcpyDeviceToHost ) );
   }
}

/* ---------------------------------------------------------------------------------------------
   The bits of a text
   --------------------------------------------------------------------------------------------- */

/* The sum of -log2 P of all tokens but the first, as from bn_lm_bits_warm with
 * the warm-up given to bn_cuda_new: windows of L predictions one after another,
 * every one from a zero state or after its warm-up, where L and the number of
 * windows computed at once were given to bn_cuda_new. The places after the end
 * of the text get the token 0 and are not counted. A place depends only on the
 * tokens before it, so they change nothing. The result is -1 when count is
 * below 2.
 */
extern "C" double bn_cuda_bits( void *cargo, const real *p, const bn_token *ids, long count )
{
   cudaRun *run = ( cudaRun * ) cargo;
   int      L = run->L, batch = run->batch;
   long     windows;
   double   nats = 0;

   if( count < 2 )
      return -1;

   windows = ( count - 1 + L - 1 ) / L;
   CUDA( cudaMemcpy( run->p, p, sizeof( float ) * run->np, cudaMemcpyHostToDevice ) );

   for( long first = 0; first < windows; first += batch )
   {
      for( int b = 0; b < batch; ++b )
      {
         long from = ( first + b ) * L;

         /* The windows after the end of the text only fill the batch and are
          * not counted. They get no warm-up, which would read after the end.
          */
         run->hostAt[ b ] = IIF( first + b < windows, from, 0 );
         for( int t = 0; t <= L; ++t )
            run->hostTok[ b * ( L + 1 ) + t ] = IIF( from + t < count, ( int ) ids[ from + t ], 0 );
      }
      CUDA( cudaMemcpy( run->tok, run->hostTok, sizeof( int ) * batch * ( L + 1 ), cudaMemcpyHostToDevice ) );
      if( run->warm > 0 )
         sendWarm( run, ids, run->hostAt );
      forward( run );
      CUDA( cudaGetLastError() );
      CUDA( cudaMemcpy( run->hostLoss, run->loss, sizeof( float ) * run->rows, cudaMemcpyDeviceToHost ) );

      /* The windows are added in their order in the text. */
      for( int b = 0; b < batch && first + b < windows; ++b )
      {
         long   from = ( first + b ) * L;
         int    n = IIF( count - 1 - from < L, ( int )( count - 1 - from ), L );
         double window = 0;

         for( int t = 0; t < n; ++t )
            window += run->hostLoss[ b * L + t ];
            
         nats += window;
      }
   }

   return nats / log( 2.0 );
}

/* ---------------------------------------------------------------------------------------------
   Start, check and end
   --------------------------------------------------------------------------------------------- */

/* The card is printed once in a program. */
static void sayCard( void )
{
   static int     s_said = 0;
   cudaDeviceProp card;

   if( s_said )
      return;
   s_said = 1;

   CUDA( cudaGetDeviceProperties( &card, 0 ) );
   printf( "CUDA on %s, %.1f GB, the numbers float\n", card.name, card.totalGlobalMem / 1e9 );
}

/* Prints the card. The result is 0 when there is no card with CUDA. */
extern "C" int bn_cuda_card( void )
{
   int count = 0;

   if( cudaGetDeviceCount( &count ) != cudaSuccess || count < 1 )
   {
      printf( "No graphics card with CUDA was found\n" );
      return 0;
   }
   sayCard();

   return 1;
}

extern "C" void *bn_cuda_new( const bn_lm *lm, int L, int batch, double drop, int warm )
{
   cudaRun       *run;
   bn_rnn         net = { lm->H, lm->D, lm->groups, lm->limit, lm->reach };
   bn_rnn         upper = { lm->H, lm->H, lm->groups, lm->limit, lm->reach };
   int           *rowAt, *rowFar, *owner;
   int            count = 0;
   int            layers = bn_lm_layers( lm );
   int            needsHead = lm->lnorm || lm->tied;
   size_t         first, upperSize, skipAt;

   if( sizeof( real ) != sizeof( float ) )
   {
      printf( "CUDA needs the library built with REAL=float, as make cuda does\n" );
      return NULL;
   }
   if( lm->head < 0 || ( needsHead && lm->head < 1 ) || ( lm->tied && lm->head != lm->D ) )
   {
      printf( "CUDA: LayerNorm and the tied table need the middle layer of the readout, and the tied table\n"
              "needs it as wide as the numbers of a token\n" );
      return NULL;
   }
   if( layers > MAX_LAYERS || warm < 0 )
   {
      printf( "CUDA takes at most %d layers, and the warm-up cannot be below 0\n", MAX_LAYERS );
      return NULL;
   }
   if( cudaGetDeviceCount( &count ) != cudaSuccess || count < 1 )
   {
      printf( "No graphics card with CUDA was found\n" );
      return NULL;
   }

   run = ( cudaRun * ) bn_alloc( 1, sizeof( cudaRun ) );
   run->lm = *lm;
   run->H = lm->H;
   run->D = lm->D;
   run->V = lm->V;
   run->G = lm->groups;
   run->m = lm->H / lm->groups;
   run->head = lm->head;
   run->lnorm = lm->lnorm != 0;
   run->reach = lm->reach;
   run->layers = layers;
   run->tied = lm->tied != 0;
   run->width = IIF( run->head > 0, run->head, run->H );
   run->L = L;
   run->batch = batch;
   run->rows = L * batch;
   run->warm = warm;
   run->drop = IIF( drop > 0, IIF( drop < 0.9, drop, 0.9 ), 0 );   /* as bn_lm_run_drop takes it */
   run->most = IIF( warm > L, warm, L );
   run->crossSize = run->m * run->m * readsBefore( run->reach, run->G );

   /* The first layer, the table of tokens and the readout, as in a model with
    * one layer.
    */
   run->layer[ 0 ].X = run->D;
   run->layer[ 0 ].W = 0;
   run->layer[ 0 ].C = ( size_t ) run->H * run->m;
   run->layer[ 0 ].U = run->layer[ 0 ].C + run->crossSize;
   run->layer[ 0 ].b = run->layer[ 0 ].U + ( size_t ) run->H * run->D;
   run->layer[ 0 ].Vg = run->layer[ 0 ].b + run->H;
   run->layer[ 0 ].c = run->layer[ 0 ].Vg + ( size_t ) run->G * run->D;
   run->table = run->layer[ 0 ].c + run->G;
   run->A = run->table + ( size_t ) run->V * run->D;
   run->a = run->A + ( size_t ) run->head * run->H;
   run->O = run->a + run->head;
   run->o = run->O + IIF( run->tied, 0, ( size_t ) run->V * run->width );
   run->S = IIF( run->tied, run->table, run->O );
   run->nw = run->o + run->V;
   run->nb = run->nw + run->head;
   first = run->o + run->V + IIF( run->lnorm, 2 * ( size_t ) run->head, 0 );

   /* The layers above the first, then their norms. */
   upperSize = ( size_t ) run->H * run->m + run->crossSize + ( size_t ) run->H * run->H + run->H +
               ( size_t ) run->G * run->H + run->G;
   skipAt = first + ( size_t )( layers - 1 ) * upperSize;
   for( int k = 1; k < layers; ++k )
   {
      cudaLayer *ly = &run->layer[ k ];

      ly->X = run->H;
      ly->W = first + ( size_t )( k - 1 ) * upperSize;
      ly->C = ly->W + ( size_t ) run->H * run->m;
      ly->U = ly->C + run->crossSize;
      ly->b = ly->U + ( size_t ) run->H * run->H;
      ly->Vg = ly->b + run->H;
      ly->c = ly->Vg + ( size_t ) run->G * run->H;
      ly->nw = skipAt + ( size_t )( k - 1 ) * 2 * run->H;
      ly->nb = ly->nw + run->H;
   }
   run->np = skipAt + ( size_t )( layers - 1 ) * 2 * run->H;

   /* The library counts the parameters in int64_t. On the card the weights
    * between the groups are counted in int, and cuBLAS takes the size of the
    * gradient as an int, so a model above the limit of int is refused here.
    */
   if( bn_lm_size( lm ) > 2147483647 )
   {
      printf( "CUDA: the model has more parameters than an int holds, about 2 billion, and the card does not take it yet\n" );
      free( run );
      return NULL;
   }

   /* The places have to be the same as in the library. */
   if( run->np != ( size_t ) bn_lm_size( lm ) || run->layer[ 0 ].C != ( size_t ) bn_rnn_cross_at( &net ) ||
       run->crossSize != bn_rnn_cross_size( &net ) || run->table != ( size_t ) bn_rnn_size( &net ) ||
       upperSize != ( size_t ) bn_rnn_size( &upper ) )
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

   BLAS( cublasCreate( &run->blas ) );
   run->hostTok = ( int * ) bn_alloc( ( size_t ) batch * ( L + 1 ), sizeof( int ) );
   run->hostLoss = ( float * ) bn_alloc( run->rows, sizeof( float ) );
   run->hostAt = ( long * ) bn_alloc( batch, sizeof( long ) );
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

   /* The buffers of the forward pass of the state are used by the warm-up too. */
   size_t most = ( size_t ) batch * run->most;

   if( warm > 0 )
   {
      run->hostWarm = ( int * ) bn_alloc( ( size_t ) batch * warm, sizeof( int ) );
      run->hostStart = ( int * ) bn_alloc( batch, sizeof( int ) );
      run->wtok = cardInts( ( size_t ) batch * warm );
      run->start = cardInts( batch );
   }
   run->x = cardFloats( most * run->D );
   for( int k = 0; k < layers; ++k )
   {
      cudaLayer *ly = &run->layer[ k ];

      ly->ux = cardFloats( most * run->H );
      ly->vx = cardFloats( most * run->G );
      ly->h = cardFloats( ( size_t ) batch * ( run->most + 1 ) * run->H );
      ly->cand = cardFloats( most * run->H );
      ly->gate = cardFloats( most * run->H );
      ly->hs = cardFloats( most * run->H );
      if( warm > 0 )
         ly->h0 = cardFloats( ( size_t ) batch * run->H );
      ly->ds = cardFloats( ( size_t ) run->rows * run->H );
      ly->dag = cardFloats( ( size_t ) run->rows * run->G );
      ly->gin = cardFloats( ( size_t ) run->rows * ly->X );
      if( k > 0 )
      {
         ly->sum = cardFloats( most * run->H );
         ly->fed = cardFloats( most * run->H );
         ly->mean = cardFloats( most );
         ly->rstd = cardFloats( most );
      }
   }
   /* The sum of the layers 0 .. 0 is the states of the first layer. */
   run->layer[ 0 ].sum = run->layer[ 0 ].hs;
   run->top = run->layer[ layers - 1 ].sum;

   run->z = cardFloats( ( size_t ) run->rows * run->head );
   if( run->lnorm )
   {
      run->u = cardFloats( ( size_t ) run->rows * run->head );
      run->mean = cardFloats( run->rows );
      run->rstd = cardFloats( run->rows );
   }
   run->lg = cardFloats( ( size_t ) run->rows * run->V );
   run->loss = cardFloats( run->rows );
   run->dz = cardFloats( ( size_t ) run->rows * run->head );
   run->gh = cardFloats( ( size_t ) run->rows * run->H );
   run->g = cardFloats( ( size_t ) batch * run->H );
   run->gf = cardFloats( ( size_t ) batch * run->H );
   if( layers > 1 )
      run->tmpH = cardFloats( ( size_t ) run->rows * run->H );
   if( run->drop > 0 )
   {
      run->hostKeepX = ( real * ) bn_alloc( ( size_t ) run->rows * run->D, sizeof( real ) );
      run->hostKeepZ = ( real * ) bn_alloc( ( size_t ) run->rows * run->head + 1, sizeof( real ) );
      run->keepX = cardFloats( ( size_t ) run->rows * run->D );
      run->keepZ = cardFloats( ( size_t ) run->rows * run->head );
      run->zd = cardFloats( ( size_t ) run->rows * run->head );
   }

   sayCard();

   return run;
}

typedef struct
{
   const real *grad;
   size_t      np;
} givenGrad;

/* Hands a gradient computed before over to the trainer of the check. */
static double givenBatch( void *cargo, const real *, const bn_token *, const long *, int, int, real *grad )
{
   givenGrad *given = ( givenGrad * ) cargo;

   memcpy( grad, given->grad, sizeof( real ) * given->np );

   return 0;
}

/* The windows of the check do not come from the rng of training, so training
 * goes on as if there were no check. After the gradients one step is checked:
 * the library and the card start from the same parameters and the same
 * gradient, and the parameters after the step have to agree. This step has a
 * limit so small that every block W_j is made smaller, and it takes the sum
 * of the gradients of the windows for the gradient, which is long enough to
 * be clipped. The blocks W_j, which the limit has made small, are compared
 * once more by themselves, with their own size. After the check the card
 * keeps nothing of it.
 *
 * The result is 0 when the gradients differ too much, 1 when only the step
 * does, and then the card can still compute the windows, and 2 when both
 * agree.
 */
extern "C" int bn_cuda_check( void *cargo, const bn_lm *lm, const bn_lm_setup *setup, const real *p,
                              const bn_token *ids, long count )
{
   cudaRun   *run = ( cudaRun * ) cargo;
   bn_lm_run *cpu = bn_lm_run_new( lm, run->L );
   long      *at = ( long * ) bn_alloc( run->batch, sizeof( long ) );
   real      *card = ( real * ) bn_alloc( run->np, sizeof( real ) );
   real      *proc = ( real * ) bn_alloc( run->np, sizeof( real ) );
   double     lossCard, lossProc = 0, diff = 0, size = 0, most = 0;
   long       step = run->step;
   int        ok;

   for( int b = 0; b < run->batch; ++b )
      at[ b ] = ( long )( ( double ) b * ( count - run->L - 1 ) / run->batch );

   /* The first window starts at the beginning of the text, so with the warm-up
    * it has none, and the others have the whole one. With dropout the
    * processor gets the seeds that the card has used, so both switch off the
    * same numbers, and the card then counts its steps as before the check.
    */
   lossCard = bn_cuda_batch( run, p, ids, at, run->batch, run->L, card );
   run->step = step;
   for( int b = 0; b < run->batch; ++b )
   {
      int w = IIF( at[ b ] < run->warm, ( int ) at[ b ], run->warm );

      if( run->drop > 0 )
         bn_lm_run_drop( cpu, run->drop, bn_lm_drop_seed( step, at[ b ], b ) );
      lossProc += bn_lm_loss_warm( cpu, p, ids + at[ b ] - w, w, run->L, proc );
   }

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

   if( ok )
   {
      bn_lm          tight = *lm;
      bn_lm_setup    one = *setup;
      bn_lm_trainer *trainer;
      bn_adam       *adam = bn_adam_new( ( int64_t ) run->np );
      real          *stepped = ( real * ) bn_alloc( run->np, sizeof( real ) );
      givenGrad      given = { card, run->np };
      size_t         blocksW = ( size_t ) run->G * run->m * run->m;
      double         diffW = 0, sizeW = 0;
      bn_rng         rng;

      tight.limit = CHECK_LIMIT;
      one.batch = 1;
      if( one.steps < 2 )
         one.steps = 2;

      /* The step of the library, after which proc holds its parameters. */
      memcpy( proc, p, sizeof( real ) * run->np );
      bn_rng_seed( &rng, 1 );
      trainer = bn_lm_trainer_new( &tight, &one );
      bn_lm_trainer_batch( trainer, givenBatch, &given );
      bn_lm_trainer_step( trainer, proc, ids, count, &rng );
      bn_lm_trainer_free( trainer );

      /* The step of the card, where the parameters and the gradient of the
       * windows above still are.
       */
      run->lm.limit = CHECK_LIMIT;
      bn_cuda_own( run, &one );
      run->held = 1;
      bn_cuda_update( run, stepped, adam, one.lr, 0 );
      bn_cuda_fetch( run, stepped );
      run->lm.limit = lm->limit;
      run->own = 0;
      run->held = 0;
      run->adam = NULL;

      diff = 0;
      size = 0;
      for( size_t i = 0; i < run->np; ++i )
      {
         double d = ( double ) stepped[ i ] - proc[ i ];
         double change = ( double ) proc[ i ] - p[ i ];

         diff += d * d;
         size += change * change;
         if( i < blocksW )
         {
            diffW += d * d;
            sizeW += ( double ) proc[ i ] * proc[ i ];
         }
      }
      diff = sqrt( diff / IIF( size > 0, size, 1 ) );
      diffW = sqrt( diffW / IIF( sizeW > 0, sizeW, 1 ) );
      ok = IIF( diff <= STEP_MOST && diffW <= STEP_MOST, 2, 1 );

      printf( "Check of one step against the library: the parameters differ by %.2e of the change in the step, "
              "the blocks W_j after the limit by %.2e of their size%s\n",
              diff, diffW, IIF( ok == 2, "", ", TOO MUCH" ) );

      bn_adam_free( adam );
      free( stepped );
   }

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

   float *cards[] = { run->p,  run->grad, run->x,   run->z,  run->lg,   run->loss, run->dz,  run->gh,
                      run->g,  run->gf,   run->u,   run->mean, run->rstd, run->tmpH,
                      run->am, run->av,   run->pv,  run->pu, run->pw,   run->keepX, run->keepZ, run->zd };

   for( size_t i = 0; i < sizeof( cards ) / sizeof( cards[ 0 ] ); ++i )
      cudaFree( cards[ i ] );
   for( int k = 0; k < run->layers; ++k )
   {
      cudaLayer *ly = &run->layer[ k ];
      /* The sum of the first layer is its hs, which is freed once. */
      float     *own[] = { ly->ux, ly->vx, ly->h, ly->cand, ly->gate, ly->hs, ly->ds, ly->dag, ly->gin,
                           IIF( k > 0, ly->sum, ( float * ) NULL ), ly->fed, ly->mean, ly->rstd, ly->h0 };

      for( size_t i = 0; i < sizeof( own ) / sizeof( own[ 0 ] ); ++i )
         cudaFree( own[ i ] );
   }
   cudaFree( run->tok );
   cudaFree( run->wtok );
   cudaFree( run->start );
   cudaFree( run->rowAt );
   cudaFree( run->rowFar );
   cudaFree( run->owner );
   cublasDestroy( run->blas );
   free( run->hostTok );
   free( run->hostLoss );
   free( run->hostWarm );
   free( run->hostStart );
   free( run->hostAt );
   free( run->hostKeepX );
   free( run->hostKeepZ );
   free( run );
}
