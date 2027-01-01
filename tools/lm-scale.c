/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-scale.c
 *
 */

/* Writes copies of a language model whose scores of the next token are
 * multiplied by a factor.
 *
 *    bin/lm-scale model directory factor [factor ...]
 *
 * For every factor the file directory/NAME-bFACTOR.model is written, where NAME
 * is the name of the model file without its directory and without .model, and
 * FACTOR is written as given. A factor below 1 makes the probabilities flatter.
 * Only O and o change, so the state, the norms of W_j and q stay the same.
 * bin/lm-eval scores the copies.
 *
 * In a model with a tied table O is the table of tokens, which the network
 * reads too. There o changes together with w and b of the norm before the
 * scores, see bn_lm_scale_scores, so such a model needs that norm. The keys of
 * the cache are then multiplied by the factor, so with a copy the THETA of
 * bin/lm-eval and of the window has to be divided by factor x factor to get
 * the same cache.
 */

#include "spatia.h"
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( int argc, char **argv )
{
   const char *name;
   size_t      length;
   bn_lm       lm;
   real       *p;
   real       *copy;
   size_t      np;
   int         failed = 0;

   if( argc < 4 )
   {
      printf( "lm-scale model directory factor [factor ...]\n"
              "   writes directory/NAME-bFACTOR.model for every factor, with the scores multiplied by it\n" );
      return 1;
   }

   p = bn_lm_load( &lm, argv[ 1 ] );
   if( p == NULL )
   {
      printf( "Wrong file of a model: %s\n", argv[ 1 ] );
      return 1;
   }

   /* In a model with a tied table O is the table of tokens, which the network
    * reads too. Its scores are multiplied through the norm before them, and
    * without that norm they cannot be multiplied alone.
    */
   if( lm.tied && !lm.lnorm )
   {
      printf( "The model has a tied table of tokens and no norm before the scores, so they cannot be scaled: %s\n",
              argv[ 1 ] );
      free( p );
      return 1;
   }

   name = argv[ 1 ];
   for( const char *c = argv[ 1 ]; *c; ++c )
      if( *c == '/' || *c == '\\' )
         name = c + 1;
   length = strlen( name );
   if( length > 6 && strcmp( name + length - 6, ".model" ) == 0 )
      length -= 6;

   np = ( size_t ) bn_lm_size( &lm );
   copy = bn_alloc( np, sizeof( real ) );

   bn_print_run();
   printf( "Copies of %s\n", argv[ 1 ] );
   if( lm.tied )
      printf( "The table of tokens is tied, so the keys of the cache are multiplied too: "
              "divide THETA by factor x factor\n" );

   for( int k = 3; k < argc; ++k )
   {
      char  *end;
      double factor = strtod( argv[ k ], &end );
      size_t size = strlen( argv[ 2 ] ) + length + strlen( argv[ k ] ) + 16;
      char  *file = bn_alloc( size, 1 );

      snprintf( file, size, "%s/%.*s-b%s.model", argv[ 2 ], ( int ) length, name, argv[ k ] );
      if( end == argv[ k ] || *end != 0 || !( factor > 0 && factor <= DBL_MAX ) )
      {
         printf( "   wrong factor: %s\n", argv[ k ] );
         failed = 1;
      }
      else
      {
         memcpy( copy, p, np * sizeof( real ) );
         bn_lm_scale_scores( &lm, copy, factor );
         if( bn_lm_save( &lm, copy, file ) )
            printf( "   factor %-6s %s\n", argv[ k ], file );
         else
         {
            printf( "   cannot write %s\n", file );
            failed = 1;
         }
      }
      fflush( stdout );
      free( file );
   }

   free( copy );
   free( p );

   return failed;
}
