/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: norm.c
 *
 */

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

// Return the sum of a[ j ] * x[ j ] over n numbers, added in eight sums
double bn_dot( const real *a, const real *x, int64_t n )
{
   double  s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
   int64_t j  = 0;

   for( ; j + BN_DOT_PARTS <= n; j += BN_DOT_PARTS )
   {
      s0 += ( double ) a[ j     ] * x[ j     ];
      s1 += ( double ) a[ j + 1 ] * x[ j + 1 ];
      s2 += ( double ) a[ j + 2 ] * x[ j + 2 ];
      s3 += ( double ) a[ j + 3 ] * x[ j + 3 ];
      s4 += ( double ) a[ j + 4 ] * x[ j + 4 ];
      s5 += ( double ) a[ j + 5 ] * x[ j + 5 ];
      s6 += ( double ) a[ j + 6 ] * x[ j + 6 ];
      s7 += ( double ) a[ j + 7 ] * x[ j + 7 ];
   }
   for( ; j < n; ++j )
      s0 += ( double ) a[ j ] * x[ j ];

   return ( ( s0 + s1 ) + ( s2 + s3 ) ) + ( ( s4 + s5 ) + ( s6 + s7 ) );
}

void bn_matvec( const real *A, const real *x, real *y, int m, int n )
{
   for( int i = 0; i < m; ++i )
      y[ i ] = ( real ) bn_dot( A + ( size_t ) i * n, x, n );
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

#define SWEEPS 60
#define TURN   1e-14

// Return the L2 norm of a matrix, with the one-sided Jacobi method on rows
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
