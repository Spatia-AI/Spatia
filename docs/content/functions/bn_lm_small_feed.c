/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_feed
 *
 * $ARGUMENTS$
 * `s` - a model loaded by bn_lm_small_load().
 * `token` - the next token of the text, less than `V`.
 * `prob` - receives `V` probabilities of the token after it.
 *
 * $RETURNS$
 * bn_lm_small_feed() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_small_feed() is bn_lm_feed() for a packed model. It reads one token, remembers it in the state inside the model and tells what may come next. The next token is chosen with bn_lm_sample() as usual.
 *
 * $SEEALSO$
 * bn_lm_feed, bn_lm_small_reset, bn_lm_sample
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
   real         prob[ BN_TOKENS ];
   bn_lm_small *s;

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   if( bn_lm_save_packed( &lm, p, 8, "example.model", NULL ) == 0 )
      return 1;
   s = bn_lm_small_load( "example.model", NULL );
   if( s == NULL )
      return 1;

   bn_lm_small_feed( s, 'a', prob );
   printf( "The most probable token is %d\n", bn_lm_sample( prob, lm.V, 0, NULL ) );
   bn_lm_small_free( s );
   free( p );

   return 0;
}
