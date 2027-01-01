/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_bytes
 *
 * $ARGUMENTS$
 * `s` - a model loaded by bn_lm_small_load().
 *
 * $RETURNS$
 * bn_lm_small_bytes() returns the number of bytes that the model takes in memory, with its weights, scales and buffers.
 *
 * $DESCRIPTION$
 * bn_lm_small_bytes() shows what is gained by keeping a model packed. The same model after bn_lm_load() takes bn_lm_size() times `sizeof( real )` bytes for the parameters alone.
 *
 * $SEEALSO$
 * bn_lm_small_load, bn_lm_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm        lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng       rng;
   real        *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   bn_lm_small *s;

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   if( bn_lm_save_packed( &lm, p, 8, "example.model", NULL ) == 0 )
      return 1;
   s = bn_lm_small_load( "example.model", NULL );
   if( s == NULL )
      return 1;

   printf( "%lld packed\n", ( long long ) bn_lm_small_bytes( s ) );
   printf( "%lld not packed\n", ( long long ) bn_lm_size( &lm ) * bn_real_size() );
   bn_lm_small_free( s );
   free( p );

   return 0;
}
