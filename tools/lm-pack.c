/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-pack.c
 *
 */

#include "spatia.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( int argc, char **argv )
{
   static const char *s_contracts[ 4 ] = { "none", "Linf", "L2", "Linf+L2" };
   bn_lm              lm, back;
   real              *p, *q;
   bn_lm_small       *small;
   size_t             np;
   int                bits = 8;
   int                shrunk = 0;
   int64_t            bytes;
   double             plain;
   double             diff = 0, whole = 0, most = 0;

   if( argc < 3 || argc > 4 )
   {
      printf( "lm-pack model packed [bits]\n"
              "   writes the model with 8 or 16 bits for a weight, 8 without bits\n"
              "   the packed file is read like any model, for example by bin/lm-eval\n" );
      return 1;
   }
   if( argc > 3 && strcmp( argv[ 3 ], "8" ) != 0 && strcmp( argv[ 3 ], "16" ) != 0 )
   {
      printf( "The bits are 8 or 16: %s\n", argv[ 3 ] );
      return 1;
   }
   if( argc > 3 )
      bits = atoi( argv[ 3 ] );

   p = bn_lm_load( &lm, argv[ 1 ] );
   if( p == NULL )
   {
      printf( "Wrong file of a model: %s\n", argv[ 1 ] );
      return 1;
   }
   np = ( size_t ) bn_lm_size( &lm );

   bytes = bn_lm_save_packed( &lm, p, bits, argv[ 2 ], &shrunk );
   q = IIF( bytes > 0, bn_lm_load( &back, argv[ 2 ] ), NULL );
   if( q == NULL || ( size_t ) bn_lm_size( &back ) != np )
   {
      printf( "Cannot write or read back %s\n", argv[ 2 ] );
      free( p );
      free( q );
      return 1;
   }

   for( size_t i = 0; i < np; ++i )
   {
      double d = ( double ) q[ i ] - ( double ) p[ i ];

      diff += d * d;
      whole += ( double ) p[ i ] * ( double ) p[ i ];
      if( fabs( d ) > most )
         most = fabs( d );
   }
   plain = ( double ) np * sizeof( float );

   bn_print_run();
   printf( "Packed %s to %s with %d bits for a weight\n", argv[ 1 ], argv[ 2 ], bits );
   printf( "   parameters            %" PRId64 "\n", bn_lm_size( &lm ) );
   printf( "   bytes of the file     %" PRId64 ", which is %.1f%% of the parameters in float\n", bytes,
           100.0 * ( double ) bytes / plain );
   printf( "   change of weights     %.6f of their norm, at most %.6f in one weight\n",
           IIF( whole > 0, sqrt( diff / whole ), 0.0 ), most );
   printf( "   largest ||W_j||2      %.6f before and %.6f after, the limit is %.2f\n", bn_lm_norm_of( &lm, p, 2 ),
           bn_lm_norm_of( &back, q, 2 ), lm.limit );
   printf( "   blocks made smaller   %d of %d, to keep the limit\n", shrunk, bn_lm_layers( &lm ) * lm.groups );
   printf( "   contraction           %s before and %s after\n", s_contracts[ bn_lm_contracts( &lm, p ) ],
           s_contracts[ bn_lm_contracts( &back, q ) ] );
   small = bn_lm_small_load( argv[ 2 ], NULL );
   if( small )
      printf( "   memory kept packed    %" PRId64 " bytes, and %.0f bytes for the weights in float\n",
              bn_lm_small_bytes( small ), plain );
   bn_lm_small_free( small );
   printf( "Score both files with bin/lm-eval to see what the rounding costs\n" );

   free( p );
   free( q );

   return 0;
}
