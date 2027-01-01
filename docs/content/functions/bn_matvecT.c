/*
 * $DOC$
 *
 * $NAME$
 * bn_matvecT
 *
 * $ARGUMENTS$
 * `A` - the matrix, `m` rows of `n` numbers, one row after another.
 * `x` - the vector of `m` numbers.
 * `y` - receives the `n` numbers of the result.
 * `m` - the number of rows of `A`.
 * `n` - the number of columns of `A`.
 *
 * $RETURNS$
 * bn_matvecT() returns no value.
 *
 * $DESCRIPTION$
 * bn_matvecT() multiplies the transposed matrix by a vector, without changing the matrix in memory. The sizes `m` and `n` are those of `A`, the same as in bn_matvec(), so `x` is here as long as a column and `y` as long as a row.
 *
 * When bn_matvec() takes numbers forward through a layer, bn_matvecT() takes the gradient back through it.
 *
 * $NOTES$
 * `y` has to be another memory than `x` and `A`. What was in `y` before is lost.
 *
 * $SEEALSO$
 * bn_matvec
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real A[ 6 ] = { 1, 2, 3,
                   4, 5, 6 };
   real x[ 2 ] = { 1, 1 };
   real y[ 3 ];

   bn_matvecT( A, x, y, 2, 3 );
   printf( "%g %g %g\n", ( double ) y[ 0 ], ( double ) y[ 1 ], ( double ) y[ 2 ] );

   return 0;
}
