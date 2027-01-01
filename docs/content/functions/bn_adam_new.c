/*
 * $DOC$
 *
 * $NAME$
 * bn_adam_new
 *
 * $ARGUMENTS$
 * `n` - the number of parameters to be trained.
 *
 * $RETURNS$
 * bn_adam_new() returns the new state of the optimizer. It never returns `NULL`, because without memory the program ends, as in bn_alloc().
 *
 * $DESCRIPTION$
 * bn_adam_new() prepares the Adam optimizer. For every parameter it keeps two numbers, the running mean of the gradient and the running mean of its square, so the state takes twice as much memory as the parameters.
 *
 * A program that trains a language model does not need it, because bn_lm_trainer_new() makes an optimizer of its own. The function is useful for training something else, such as the network of bn_rnn_backward() with a readout written by the program.
 *
 * $SEEALSO$
 * bn_adam_step, bn_adam_free, bn_lm_trainer_new
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_adam *adam = bn_adam_new( 100 );

   printf( "%lld parameters, %ld steps\n", ( long long ) adam->n, adam->t );
   bn_adam_free( adam );

   return 0;
}
