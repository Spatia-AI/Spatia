/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_bits_carried
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens of the text.
 * `count` - how many tokens there are, at least 2.
 *
 * $RETURNS$
 * bn_lm_bits_carried() returns the number of bits of the whole text, or -1 as bn_lm_bits() does.
 *
 * $DESCRIPTION$
 * bn_lm_bits_carried() reads the text from the first token to the last without ever setting the state to zero. This is how bn_lm_feed() works, so the result tells how the model does when it reads one long text.
 *
 * A text made of many separate pieces may come out worse here than in bn_lm_bits(), because the state carries over from one piece to another. The function reads one token after another on one core, so it is slower than bn_lm_bits() with threads.
 *
 * $SEEALSO$
 * bn_lm_bits, bn_lm_bits_warm, bn_lm_small_bits, bn_lm_feed
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   bn_lm       lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng      rng;
   real       *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   const char *text = "to be or not to be, that is the question";
   bn_token    ids[ 64 ];
   long        count = ( long ) strlen( text );

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   printf( "%.3f\n", bn_lm_bits_carried( &lm, p, ids, count ) );
   free( p );

   return 0;
}
