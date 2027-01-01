/*
 * $DOC$
 *
 * $NAME$
 * bn_dot
 *
 * $ARGUMENTS$
 * `a` - the first vector.
 * `x` - the second vector.
 * `n` - the number of elements of each of them.
 *
 * $RETURNS$
 * bn_dot() returns the sum of the products of the elements, as a `double`.
 *
 * $DESCRIPTION$
 * bn_dot() multiplies two vectors element by element and adds the products. Most of the work of a model is done by this function.
 *
 * The products are added in `BN_DOT_PARTS` separate sums, which are joined at the end. Thanks to this the compiler can count several numbers at once. The order of adding is always the same, so the same numbers give the same result.
 *
 * $SEEALSO$
 * bn_matvec, bn_norm
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real a[ 3 ] = { 1, 2, 3 };
   real x[ 3 ] = { 4, 5, 6 };

   printf( "%g\n", bn_dot( a, x, 3 ) );

   return 0;
}
