/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: norm.c
 *
 */

/* Norms of vectors and matrices and the products A x and A^T x. */
#include "spatia.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

int bn_real_size( void )
{
   return ( int ) sizeof( real );
}

real bn_norm( const real *x, int64_t n, int nt )
{
   double s = 0;

   if( nt == 1 )
   {
      for( int64_t i = 0; i < n; ++i )
         s += fabs( ( double ) x[ i ] );

      return ( real ) s;
   }

   if( nt == 2 )
   {
      for( int64_t i = 0; i < n; ++i )
         s += ( double ) x[ i ] * x[ i ];

      return ( real ) sqrt( s );
   }

   for( int64_t i = 0; i < n; ++i )
   {
      double a = fabs( ( double ) x[ i ] );

      if( a > s )
         s = a;
   }

   return ( real ) s;
}

void bn_matvec( const real *A, const real *x, real *y, int m, int n )
{
   for( int i = 0; i < m; ++i )
   {
      const real *row = A + ( size_t ) i * n;
      double      s = 0;

      for( int j = 0; j < n; ++j )
         s += ( double ) row[ j ] * x[ j ];

      y[ i ] = ( real ) s;
   }
}

void bn_matvecT( const real *A, const real *x, real *y, int m, int n )
{
   for( int j = 0; j < n; ++j )
      y[ j ] = 0;

   for( int i = 0; i < m; ++i )
   {
      const real *row = A + ( size_t ) i * n;

      for( int j = 0; j < n; ++j )
         y[ j ] += row[ j ] * x[ i ];
   }
}

static real maxColumnSum( const real *A, int m, int n )
{
   double best = 0;

   for( int j = 0; j < n; ++j )
   {
      double s = 0;

      for( int i = 0; i < m; ++i )
         s += fabs( ( double ) A[ ( size_t ) i * n + j ] );

      if( s > best )
         best = s;
   }

   return ( real ) best;
}

static real maxRowSum( const real *A, int m, int n )
{
   double best = 0;

   for( int i = 0; i < m; ++i )
   {
      double s = 0;

      for( int j = 0; j < n; ++j )
         s += fabs( ( double ) A[ ( size_t ) i * n + j ] );

      if( s > best )
         best = s;
   }

   return ( real ) best;
}

real bn_opnorm( const real *A, int m, int n, int nt, int iters, real *v, real *u, real *w )
{
   real length;

   if( nt == 1 )
      return maxColumnSum( A, m, n );

   if( nt == 0 )
      return maxRowSum( A, m, n );

   /* In L2 the power method is used on A^T A. The start is always the same, so
    * the result can be repeated.
    */
   for( int j = 0; j < n; ++j )
      v[ j ] = ( real )( 1.0 + 0.01 * ( j % 7 ) );

   length = bn_norm( v, n, 2 );
   for( int j = 0; j < n; ++j )
      v[ j ] /= length;

   for( int k = 0; k < iters; ++k )
   {
      bn_matvec( A, v, u, m, n );
      bn_matvecT( A, u, w, m, n );

      length = bn_norm( w, n, 2 );
      if( length == 0 )
         return 0;

      for( int j = 0; j < n; ++j )
         v[ j ] = w[ j ] / length;
   }

   bn_matvec( A, v, u, m, n );

   return bn_norm( u, m, 2 );
}

#define SWEEPS 60      /* the most sweeps over all pairs of rows */
#define TURN   1e-14   /* rows are taken as orthogonal when |product| <= TURN * sum of squares of A */

/* The one-sided Jacobi method on rows. A rotation of a pair of rows does not
 * change the singular values, and when all rows are orthogonal to each other,
 * the singular values are their lengths.
 *
 * At the end the Gershgorin bound of the matrix B B^T is taken instead of the
 * longest row. The largest eigenvalue of this matrix, which is the square of
 * the norm, is not above the largest sum of |b_i . b_j| over j. The result can
 * therefore be too large by a fraction of about 1e-10, but it is never too
 * small by more than rounding, even when the rotations have not converged.
 */
double bn_opnorm_l2( const real *A, int m, int n )
{
   size_t  count = ( size_t ) m * n;
   double *B = bn_alloc( count, sizeof( double ) );
   double  total = 0;
   double  best = 0;
   int     turned = 1;

   for( size_t i = 0; i < count; ++i )
   {
      B[ i ] = A[ i ];
      total += B[ i ] * B[ i ];
   }

   for( int sweep = 0; sweep < SWEEPS && turned; ++sweep )
   {
      turned = 0;

      for( int a = 0; a + 1 < m; ++a )
      {
         double *x = B + ( size_t ) a * n;

         for( int b = a + 1; b < m; ++b )
         {
            double *y = B + ( size_t ) b * n;
            double  xx = 0;
            double  yy = 0;
            double  xy = 0;

            for( int j = 0; j < n; ++j )
            {
               xx += x[ j ] * x[ j ];
               yy += y[ j ] * y[ j ];
               xy += x[ j ] * y[ j ];
            }

            if( fabs( xy ) > TURN * total )
            {
               /* A rotation that makes the new rows x and y orthogonal, where t
                * is the tangent of the angle.
                */
               double zeta = ( yy - xx ) / ( 2 * xy );
               double t = IIF( zeta < 0, -1, 1 ) / ( fabs( zeta ) + sqrt( 1 + zeta * zeta ) );
               double c = 1 / sqrt( 1 + t * t );
               double s = c * t;

               for( int j = 0; j < n; ++j )
               {
                  double xj = x[ j ];

                  x[ j ] = c * xj - s * y[ j ];
                  y[ j ] = s * xj + c * y[ j ];
               }
               turned = 1;
            }
         }
      }
   }

   for( int a = 0; a < m; ++a )
   {
      const double *x = B + ( size_t ) a * n;
      double        sum = 0;

      for( int b = 0; b < m; ++b )
      {
         const double *y = B + ( size_t ) b * n;
         double        xy = 0;

         for( int j = 0; j < n; ++j )
            xy += x[ j ] * y[ j ];

         sum += fabs( xy );
      }

      if( sum > best )
         best = sum;
   }

   free( B );

   return sqrt( best );
}

void bn_clamp_norm( real *A, int64_t count, real current, real target )
{
   if( current > target )
   {
      real scale = target / current;

      for( int64_t i = 0; i < count; ++i )
         A[ i ] *= scale;
   }
}
