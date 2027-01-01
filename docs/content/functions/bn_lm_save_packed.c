/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_save_packed
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model. They are not changed.
 * `bits` - the number of bits for one weight, 8 or 16.
 * `file` - the name of the file.
 * `shrunk` - receives the number of blocks W_j that had to be made slightly smaller, or `NULL` when it is not needed.
 *
 * $RETURNS$
 * bn_lm_save_packed() returns the number of bytes of the file, or 0 when the model was not saved.
 *
 * $DESCRIPTION$
 * bn_lm_save_packed() writes a smaller copy of a model. Every weight becomes a whole number of 8 or 16 bits, and every row of a matrix and every block W_j has a scale of its own, so that small weights are not lost next to large ones. The biases and the norms are kept as `float`. With 8 bits the file is about 4 times smaller than a model of `float`, and with 16 bits about 2 times.
 *
 * Rounding could push the norm of a block W_j over the limit. Such a block gets a slightly smaller scale, and the packed model stays a contraction. `shrunk` tells how many there were.
 *
 * The file is read by bn_lm_load(), which unpacks it, and by bn_lm_small_load(), which keeps it packed in memory. Both work with every `REAL`.
 *
 * $NOTES$
 * The rounded model predicts slightly worse. Measure it with bn_lm_bits() next to the original.
 *
 * A model with a weight that is not a number is not saved.
 *
 * $SEEALSO$
 * bn_lm_save, bn_lm_load, bn_lm_small_load, bn_lm_bits
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm   lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng  rng;
   real   *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   int     shrunk;
   int64_t bytes;

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   bytes = bn_lm_save_packed( &lm, p, 8, "example.model", &shrunk );
   printf( "%lld bytes, %d blocks made smaller\n", ( long long ) bytes, shrunk );
   free( p );

   return 0;
}
