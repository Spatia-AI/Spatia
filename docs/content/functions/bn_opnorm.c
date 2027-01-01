/*
 * $DOC$
 *
 * $NAME$
 * bn_opnorm
 *
 * $ARGUMENTS$
 * `A` - the matrix, `m` rows of `n` numbers.
 * `m` - the number of rows.
 * `n` - the number of columns.
 * `nt` - the kind of the norm of the vectors: 1 for the sum of absolute values, 2 for the Euclidean length, and 0 for the largest absolute value.
 * `iters` - the number of steps of the power method, used only with `nt` 2.
 * `v` - room for `n` numbers, used only with `nt` 2.
 * `u` - room for `m` numbers, used only with `nt` 2.
 * `w` - room for `n` numbers, used only with `nt` 2.
 *
 * $RETURNS$
 * bn_opnorm() returns the operator norm, the greatest number of times by which the matrix can lengthen a vector.
 *
 * $DESCRIPTION$
 * bn_opnorm() tells how strongly a matrix stretches vectors. A matrix with a norm less than 1 brings any two points closer together, and this is what the recurrent weights of Spatia need.
 *
 * With `nt` 1 the result is the largest sum of a column and with `nt` 0 the largest sum of a row, in absolute values. Both are exact, and `v`, `u` and `w` may be `NULL`. With `nt` 2 the norm is estimated by the power method, and more steps bring it nearer to the true one.
 *
 * bn_opnorm_l2() gives the exact norm for `nt` 2, but it takes more time. Training uses the quick estimate at every step and the exact norm at the end.
 *
 * $NOTES$
 * The estimate may be slightly too small, and it does not come out larger than the true norm except for rounding.
 *
 * $SEEALSO$
 * bn_opnorm_l2, bn_clamp_norm, bn_rnn_clamp
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real A[ 4 ] = { 3, 0,
                   0, 2 };
   real v[ 2 ], u[ 2 ], w[ 2 ];

   printf( "%g\n", ( double ) bn_opnorm( A, 2, 2, 2, 50, v, u, w ) );
   printf( "%g\n", ( double ) bn_opnorm( A, 2, 2, 0, 0, NULL, NULL, NULL ) );

   return 0;
}
