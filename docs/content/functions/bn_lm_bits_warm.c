/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_bits_warm
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens of the text.
 * `count` - how many tokens there are, at least 2.
 * `L` - the number of predictions in one window.
 * `warm` - the number of tokens read before each window, or 0 for none.
 *
 * $RETURNS$
 * bn_lm_bits_warm() returns the number of bits of the whole text, or -1 as bn_lm_bits() does.
 *
 * $DESCRIPTION$
 * bn_lm_bits_warm() scores a model as bn_lm_bits(), but the model reads up to `warm` tokens before every window first. They are not counted again, they only prepare the state. The result tells how the model does in the middle of a text and not at the start of it.
 *
 * Every token is read more than once, so a long warm-up takes more time.
 *
 * $SEEALSO$
 * bn_lm_bits, bn_lm_bits_carried, bn_lm_loss_warm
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
   printf( "%.3f\n", bn_lm_bits_warm( &lm, p, ids, count, 16, 0 ) );
   printf( "%.3f\n", bn_lm_bits_warm( &lm, p, ids, count, 16, 16 ) );
   free( p );

   return 0;
}
