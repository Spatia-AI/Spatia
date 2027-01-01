/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_count
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 *
 * $RETURNS$
 * bn_rnn_count() returns the number of parameters of the network, the same as bn_rnn_size().
 *
 * $DESCRIPTION$
 * bn_rnn_count() computes the number straight from a formula, and bn_rnn_size() from the places of the parts in the buffer. The two have to agree. The library compares them when it reads a model from a file, to find a damaged description of its sizes.
 *
 * $SEEALSO$
 * bn_rnn_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rnn net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };

   printf( "%d\n", bn_rnn_count( &net ) == bn_rnn_size( &net ) );

   return 0;
}
