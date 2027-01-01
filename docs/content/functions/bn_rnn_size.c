/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_size
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 *
 * $RETURNS$
 * bn_rnn_size() returns the number of parameters of the network.
 *
 * $DESCRIPTION$
 * bn_rnn_size() tells how much memory the parameters need. All of them lie in one buffer, one part after another: the blocks W_j, the weights between the groups, the matrix U of the input, the biases of the neurons, and the matrix and the biases of the gates.
 *
 * `H` has to be divisible by `groups`. Every group then has `H / groups` neurons.
 *
 * For a whole language model use bn_lm_size(), which also counts the table of tokens, the readout and all the layers.
 *
 * $SEEALSO$
 * bn_rnn_count, bn_rnn_init, bn_lm_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rnn net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };

   printf( "%lld parameters\n", ( long long ) bn_rnn_size( &net ) );

   return 0;
}
