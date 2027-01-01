/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_cross_size
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 *
 * $RETURNS$
 * bn_rnn_cross_size() returns the number of the weights between the groups, and 0 when there is only one group.
 *
 * $DESCRIPTION$
 * bn_rnn_cross_size() counts the weights with which groups read earlier groups. With `net->reach` 0 every group reads all the groups before it, and the number grows with the square of `groups`. With `reach` above 0 a group reads only that many groups before it, which makes a wide network much smaller.
 *
 * $SEEALSO$
 * bn_rnn_cross_at, bn_rnn_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rnn all  = { .H = 64, .X = 4, .groups = 8, .limit = 0.9 };
   bn_rnn near = { .H = 64, .X = 4, .groups = 8, .limit = 0.9, .reach = 2 };

   printf( "%lld %lld\n", ( long long ) bn_rnn_cross_size( &all ), ( long long ) bn_rnn_cross_size( &near ) );

   return 0;
}
