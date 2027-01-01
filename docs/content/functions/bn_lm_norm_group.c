/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_norm_group
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `group` - the number of the group, counted through all the layers, from 0 to `lm.groups` times bn_lm_layers() less 1.
 * `nt` - the kind of the norm, as in bn_lm_norm_of().
 *
 * $RETURNS$
 * bn_lm_norm_group() returns the exact norm of the block W_j of that group.
 *
 * $DESCRIPTION$
 * bn_lm_norm_group() measures one group. The first `lm.groups` numbers belong to the first layer, the next ones to the second, and so on. It is used to see how many groups have reached the limit in training.
 *
 * $SEEALSO$
 * bn_lm_norm_of, bn_lm_layers, bn_rnn_norm_group
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm  lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng rng;
   real  *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   for( int j = 0; j < lm.groups * bn_lm_layers( &lm ); ++j )
      printf( "Group %d: %.4f\n", j, bn_lm_norm_group( &lm, p, j, 2 ) );
   free( p );

   return 0;
}
