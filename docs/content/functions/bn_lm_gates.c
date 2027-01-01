/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_gates
 *
 * $ARGUMENTS$
 * `run` - the run after bn_lm_feed().
 *
 * $RETURNS$
 * bn_lm_gates() returns bn_lm_layers() rows of `lm.H` numbers from 0 to 1. They belong to the run, are not released, and change with the next token.
 *
 * $DESCRIPTION$
 * bn_lm_gates() shows how much of the old state every neuron kept while the last token was read. A gate near 1 means a slow group, which remembers for long, and a gate near 0 a fast one, which follows the newest tokens. All neurons of one group have the same gate.
 *
 * It is useful for seeing what a model has learned, for example which groups react to the end of a sentence.
 *
 * $SEEALSO$
 * bn_lm_feed, bn_lm_layers, bn_rnn_step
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
   for( int j = 0; j < lm.groups; ++j )
      printf( "Group %d: %.4f\n", j, ( double ) bn_lm_gates( run )[ j * lm.H / lm.groups ] );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
