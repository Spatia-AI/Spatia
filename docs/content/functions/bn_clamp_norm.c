/*
 * $DOC$
 *
 * $NAME$
 * bn_clamp_norm
 *
 * $ARGUMENTS$
 * `A` - the numbers to be changed, a matrix or a vector.
 * `count` - how many numbers there are.
 * `current` - their present norm.
 * `target` - the greatest norm allowed.
 *
 * $RETURNS$
 * bn_clamp_norm() returns no value.
 *
 * $DESCRIPTION$
 * bn_clamp_norm() multiplies all the numbers by `target / current` when `current` is greater than `target`, and otherwise leaves them as they are. The direction of a vector stays the same and only its length is cut.
 *
 * The function does not compute the norm itself, so it works with every kind of norm. With bn_norm() it clips a gradient, and with bn_opnorm() it keeps a matrix under a limit.
 *
 * $SEEALSO$
 * bn_norm, bn_opnorm, bn_opnorm_l2
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real g[ 2 ] = { 3, 4 };

   bn_clamp_norm( g, 2, bn_norm( g, 2, 2 ), 1 );
   printf( "%g %g\n", ( double ) g[ 0 ], ( double ) g[ 1 ] );

   return 0;
}
