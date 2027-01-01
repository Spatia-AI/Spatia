/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_feed
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new(). A `maxL` of 1 is enough.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `token` - the next token of the text, less than `lm.V`.
 * `prob` - receives `lm.V` probabilities of the token after it.
 *
 * $RETURNS$
 * bn_lm_feed() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_feed() reads one token and remembers it in the state of the run. This is the way to write a text: feed the tokens of the beginning, choose the next one with bn_lm_sample(), feed it, and so on. Every token takes the same time, however long the text already is.
 *
 * bn_lm_reply() does this whole work and returns the text. Use bn_lm_feed() when a program wants to choose the tokens in its own way. bn_lm_reset() starts a new text.
 *
 * $SEEALSO$
 * bn_lm_sample, bn_lm_reset, bn_lm_reply, bn_lm_next
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm      lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng     rng;
   real      *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   bn_lm_run *run = bn_lm_run_new( &lm, 1 );
   real       prob[ BN_TOKENS ];
   int        token = 'a';

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   for( int i = 0; i < 10; ++i )
   {
      bn_lm_feed( run, p, token, prob );
      token = bn_lm_sample( prob, lm.V, 1, &rng );
      printf( "%d ", token );
   }
   printf( "\n" );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
