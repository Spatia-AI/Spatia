/*
 * $DOC$
 *
 * $NAME$
 * bn_rng_uniform
 *
 * $ARGUMENTS$
 * `rng` - the generator, started with bn_rng_seed().
 *
 * $RETURNS$
 * bn_rng_uniform() returns a number from -1, which may come out, to 1, which never does.
 *
 * $DESCRIPTION$
 * bn_rng_uniform() draws a number, and every part of the range is equally likely. To get a number from 0 to 1, add 1 and divide by 2, as in the example.
 *
 * Each call moves the generator one step forward. bn_rng_normal() draws numbers that gather around 0.
 *
 * $SEEALSO$
 * bn_rng_seed, bn_rng_normal
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rng rng;

   bn_rng_seed( &rng, 1 );
   for( int i = 0; i < 3; ++i )
      printf( "%.4f\n", ( bn_rng_uniform( &rng ) + 1 ) / 2 );

   return 0;
}
