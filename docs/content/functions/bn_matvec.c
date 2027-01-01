/*
 * $DOC$
 *
 * $NAME$
 * bn_matvec
 *
 * $ARGUMENTS$
 * `A` - the matrix, `m` rows of `n` numbers, one row after another.
 * `x` - the vector of `n` numbers.
 * `y` - receives the `m` numbers of the result.
 * `m` - the number of rows.
 * `n` - the number of columns.
 *
 * $RETURNS$
 * bn_matvec() returns no value.
 *
 * $DESCRIPTION$
 * bn_matvec() multiplies a matrix by a vector. Element `i` of `y` is the product of row `i` of the matrix and `x`, computed by bn_dot().
 *
 * bn_matvecT() multiplies by the transposed matrix, which is needed when a gradient goes back.
 *
 * $NOTES$
 * `y` has to be another memory than `x` and `A`.
 *
 * $SEEALSO$
 * bn_matvecT, bn_dot
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real A[ 6 ] = { 1, 2, 3,
                   4, 5, 6 };
   real x[ 3 ] = { 1, 0, 1 };
   real y[ 2 ];

   bn_matvec( A, x, y, 2, 3 );
   printf( "%g %g\n", ( double ) y[ 0 ], ( double ) y[ 1 ] );

   return 0;
}
