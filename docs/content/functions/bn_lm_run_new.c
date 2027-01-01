/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_run_new
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model. The run keeps this pointer, so the structure has to live as long as the run.
 * `maxL` - the greatest number of predictions in one window, at least 1.
 *
 * $RETURNS$
 * bn_lm_run_new() returns the new run. It returns `NULL` when `maxL` is less than 1, when the model has a norm before the scores and no middle layer, or when its table is tied and `lm.head` is not equal to `lm.D`. Without memory the program ends, as in bn_alloc().
 *
 * $DESCRIPTION$
 * bn_lm_run_new() makes the buffers in which a model works: the state, the scores and everything that is needed for a gradient. The parameters are not copied, and every function takes them separately.
 *
 * To read a text one token at a time, with bn_lm_feed() or bn_lm_reply(), `maxL` 1 is enough and takes the least memory. For bn_lm_loss() and bn_lm_next() it has to be as large as the longest window.
 *
 * $NOTES$
 * Two threads must not use the same run. They can share the parameters, and each of them needs its own run.
 *
 * $SEEALSO$
 * bn_lm_run_free, bn_lm_feed, bn_lm_loss, bn_lm_reply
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

   if( run == NULL )
      return 1;

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   printf( "The run is ready\n" );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
