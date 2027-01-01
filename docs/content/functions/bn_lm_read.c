/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_read
 *
 * $ARGUMENTS$
 * `run` - the run after bn_lm_feed().
 *
 * $RETURNS$
 * bn_lm_read() returns `lm.head` numbers, or `lm.H` numbers when the model has no middle layer. They belong to the run, are not released, and change with the next token.
 *
 * $DESCRIPTION$
 * bn_lm_read() gives the numbers from which the scores of all tokens are computed. They describe the place in the text as the model sees it: places after which similar tokens come have similar numbers.
 *
 * The cache of bn_lm_cache_new() compares places by these numbers. A program can use them in the same way, for example to look for similar places in two texts with bn_dot().
 *
 * $SEEALSO$
 * bn_lm_feed, bn_lm_cache_new, bn_dot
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

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   bn_lm_feed( run, p, 'a', prob );
   printf( "%.4f\n", ( double ) bn_norm( bn_lm_read( run ), lm.H, 2 ) );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
