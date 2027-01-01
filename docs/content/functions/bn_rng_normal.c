/*
 * $DOC$
 *
 * $NAME$
 * bn_rng_normal
 *
 * $ARGUMENTS$
 * `rng` - the generator, started with bn_rng_seed().
 *
 * $RETURNS$
 * bn_rng_normal() returns a number drawn from the normal distribution with the mean 0 and the standard deviation 1.
 *
 * $DESCRIPTION$
 * bn_rng_normal() draws numbers of which most lie near 0 and very few are larger than 3. For another mean and another deviation multiply the result by the deviation and add the mean.
 *
 * One call uses two numbers of bn_rng_uniform(), from which it is computed by the Box-Muller method.
 *
 * $SEEALSO$
 * bn_rng_seed, bn_rng_uniform
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rng rng;
   double sum = 0;

   bn_rng_seed( &rng, 1 );
   for( int i = 0; i < 10000; ++i )
      sum += bn_rng_normal( &rng );
   printf( "Mean %.3f\n", sum / 10000 );

   return 0;
}
