/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_size
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 *
 * $RETURNS$
 * bn_lm_size() returns the number of parameters of the whole model.
 *
 * $DESCRIPTION$
 * bn_lm_size() tells how many numbers of the type `real` the parameters take. All of them lie in one buffer: the layers, the table of tokens, the readout and the norms. A program makes room for them before bn_lm_init(), and a gradient needs as much room again.
 *
 * Training takes more memory than the model alone, because bn_lm_trainer_new() keeps the gradient, two numbers of Adam for every parameter and, with threads, a gradient for every window.
 *
 * $SEEALSO$
 * bn_lm_init, bn_lm_load, bn_rnn_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_lm lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };

   printf( "%lld parameters\n", ( long long ) bn_lm_size( &lm ) );

   return 0;
}
