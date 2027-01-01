/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_bits
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens of the text, for example from bn_text_tokens().
 * `count` - how many tokens there are, at least 2.
 * `L` - the number of predictions in one window.
 *
 * $RETURNS$
 * bn_lm_bits() returns the number of bits that the whole text takes with this model, or -1 when `count` is less than 2 or the sizes of the model are wrong.
 *
 * $DESCRIPTION$
 * bn_lm_bits() scores a model on a text. The better the model predicts the text, the fewer bits it needs. Divide the result by the number of bytes, `predicted` of bn_text_tokens(), to get bits per byte, in which models with different dictionaries can be compared.
 *
 * The text is cut into windows, and each of them starts from a state of zeros. This is how the model is trained. bn_lm_bits_warm() gives every window some text before it, and bn_lm_bits_carried() never sets the state to zero. A library built with `THREADS=1` counts the windows on all cores.
 *
 * $NOTES$
 * Score a model on a text on which it was not trained. On its own text the result is too good.
 *
 * $SEEALSO$
 * bn_lm_bits_warm, bn_lm_bits_carried, bn_lm_bits_frequency, bn_text_tokens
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
   printf( "%.3f bits per byte\n", bn_lm_bits( &lm, p, ids, count, 16 ) / ( double )( count - 1 ) );
   free( p );

   return 0;
}
