/*
 * $DOC$
 *
 * $NAME$
 * bn_opnorm_l2
 *
 * $ARGUMENTS$
 * `A` - the matrix, `m` rows of `n` numbers. It is not changed.
 * `m` - the number of rows.
 * `n` - the number of columns.
 *
 * $RETURNS$
 * bn_opnorm_l2() returns the largest singular value of the matrix, exact up to rounding.
 *
 * $DESCRIPTION$
 * bn_opnorm_l2() computes how many times the matrix can lengthen a vector, in the Euclidean length. It turns the rows of a copy of the matrix until they are perpendicular to each other, which is the one-sided Jacobi method, and the longest row gives the norm. What is left between the rows after the turning is added to it, so the result is never below the true norm.
 *
 * It is slower than bn_opnorm(), which only estimates this norm. Use it where the result has to be certain, for example to check that a finished model is a contraction.
 *
 * $NOTES$
 * The function takes memory for a copy of the matrix in `double` and ends the program when there is none, as bn_alloc() does.
 *
 * $SEEALSO$
 * bn_opnorm, bn_rnn_clamp_exact, bn_lm_norm
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real A[ 4 ] = { 3, 0,
                   0, 2 };

   printf( "%.12f\n", bn_opnorm_l2( A, 2, 2 ) );

   return 0;
}
