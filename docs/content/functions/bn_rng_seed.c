/*
 * $DOC$
 *
 * $NAME$
 * bn_rng_seed
 *
 * $ARGUMENTS$
 * `rng` - the generator to be started.
 * `seed` - any number, also 0.
 *
 * $RETURNS$
 * bn_rng_seed() returns no value.
 *
 * $DESCRIPTION$
 * bn_rng_seed() starts a generator of random numbers. The same seed always gives the same numbers, so a training or a text can be repeated.
 *
 * The library has no generator of its own. Each function that draws takes a `bn_rng` from the program, and a program may have many of them, for example one for each thread. A copy of the structure goes on from the same place as the original.
 *
 * $NOTES$
 * The generator is made for training and not for passwords or keys.
 *
 * $SEEALSO$
 * bn_rng_uniform, bn_rng_normal
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rng a, b;

   bn_rng_seed( &a, 7 );
   bn_rng_seed( &b, 7 );
   printf( "%d\n", bn_rng_uniform( &a ) == bn_rng_uniform( &b ) );

   return 0;
}
