/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_model
 *
 * $ARGUMENTS$
 * `s` - a model loaded by bn_lm_small_load().
 * `lm` - receives the sizes of the model.
 *
 * $RETURNS$
 * bn_lm_small_model() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_small_model() gives the sizes of a packed model, the same ones that bn_lm_small_load() can give while loading. They are needed to make room for `lm.V` probabilities and for bn_lm_cache_new().
 *
 * $SEEALSO$
 * bn_lm_small_load, bn_lm_cache_new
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

   bn_lm_small_model( s, &lm );
   printf( "%d tokens\n", lm.V );
   bn_lm_small_free( s );
   free( p );

   return 0;
}
