/*
 * $DOC$
 *
 * $NAME$
 * bn_norm
 *
 * $ARGUMENTS$
 * `x` - the vector.
 * `n` - the number of its elements.
 * `nt` - the kind of the norm: 1 for the sum of absolute values, 2 for the Euclidean length, and 0 for the largest absolute value.
 *
 * $RETURNS$
 * bn_norm() returns the norm of the vector, and 0 for a vector without elements.
 *
 * $DESCRIPTION$
 * bn_norm() measures how large a vector is. The sum is kept in `double`, also when `real` is `float`.
 *
 * In training it gives the length of the gradient with `nt` 2, and bn_clamp_norm() then shortens a gradient that is too long. The norm of a matrix as a mapping is another thing and comes from bn_opnorm() or bn_opnorm_l2().
 *
 * $SEEALSO$
 * bn_clamp_norm, bn_opnorm, bn_opnorm_l2
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real x[ 2 ] = { 3, -4 };

   printf( "%g %g %g\n", ( double ) bn_norm( x, 2, 1 ), ( double ) bn_norm( x, 2, 2 ), ( double ) bn_norm( x, 2, 0 ) );

   return 0;
}
