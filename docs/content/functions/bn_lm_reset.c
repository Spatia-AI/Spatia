/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_reset
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new().
 *
 * $RETURNS$
 * bn_lm_reset() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_reset() makes the model forget the text it has read. The next bn_lm_feed() starts a new text from a state of zeros.
 *
 * A new run is already in this state. bn_lm_reply() and the functions like it call bn_lm_reset() by themselves, unless the style tells them to carry the state over.
 *
 * $SEEALSO$
 * bn_lm_feed, bn_lm_small_reset, bn_lm_reply_style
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
   real       first[ BN_TOKENS ], again[ BN_TOKENS ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   bn_lm_feed( run, p, 'a', first );
   bn_lm_reset( run );
   bn_lm_feed( run, p, 'a', again );
   printf( "%d\n", first[ 'b' ] == again[ 'b' ] );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
