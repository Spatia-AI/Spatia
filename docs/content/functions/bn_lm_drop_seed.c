/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_drop_seed
 *
 * $ARGUMENTS$
 * `step` - the number of the step, counted from 0.
 * `at` - the place in the text where the window begins.
 * `i` - the number of the window in the step, counted from 0.
 *
 * $RETURNS$
 * bn_lm_drop_seed() returns a seed for bn_lm_run_drop() or bn_lm_keep().
 *
 * $DESCRIPTION$
 * bn_lm_drop_seed() gives every window of a training a seed of its own, always the same one for the same step, place and number. Because of this the dropout does not depend on how many threads there are, or on which of them took the window.
 *
 * bn_lm_trainer_step() uses it by itself. A program needs it in a function given to bn_lm_trainer_batch().
 *
 * $SEEALSO$
 * bn_lm_run_drop, bn_lm_keep, bn_lm_trainer_batch
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   printf( "%016llx\n", ( unsigned long long ) bn_lm_drop_seed( 0, 100, 0 ) );
   printf( "%016llx\n", ( unsigned long long ) bn_lm_drop_seed( 0, 100, 1 ) );

   return 0;
}
