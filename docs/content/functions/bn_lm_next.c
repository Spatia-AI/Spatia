/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_next
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new() for at least `L` tokens.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens of the text.
 * `L` - how many tokens there are, at least 1.
 * `prob` - receives `lm.V` probabilities, one for every token of the dictionary.
 *
 * $RETURNS$
 * bn_lm_next() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_next() reads a short text from the beginning and tells what may come after it. All the probabilities add up to 1.
 *
 * Every call reads the whole text again. To write a text token by token use bn_lm_feed(), which keeps the state and reads only the new token.
 *
 * $NOTES$
 * The text that is being read with bn_lm_feed() in the same run keeps its state. In a model with a middle layer bn_lm_read() gives the numbers of that text again only after the next bn_lm_feed().
 *
 * $SEEALSO$
 * bn_lm_feed, bn_lm_read, bn_lm_sample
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
   bn_lm_run  *run = bn_lm_run_new( &lm, 8 );
   real        prob[ BN_TOKENS ];

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   bn_lm_next( run, p, ids, 8, prob );
   printf( "The probability of a space is %.4f\n", ( double ) prob[ ' ' ] );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
