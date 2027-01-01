/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_keep
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `rate` - the part of the numbers to be switched off, as in bn_lm_run_drop().
 * `seed` - the seed, as in bn_lm_run_drop().
 * `L` - the number of predictions of the window.
 * `keepX` - receives `L` rows of `lm.D` numbers, for the numbers of the tokens.
 * `keepZ` - receives `L` rows of `lm.head` numbers, for the middle layer. It may be `NULL` when the model has no middle layer.
 *
 * $RETURNS$
 * bn_lm_keep() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_keep() draws the numbers by which bn_lm_loss() multiplies during the dropout. A number that is switched off gets 0, and one that stays gets `1 / ( 1 - rate )`.
 *
 * The library uses it by itself. A program needs it only when it computes the windows somewhere else, for example on a graphics card through bn_lm_trainer_batch(), and wants exactly the same dropout as the library.
 *
 * $SEEALSO$
 * bn_lm_run_drop, bn_lm_drop_seed, bn_lm_trainer_batch
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_lm lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   real  keepX[ 2 * 16 ];
   int   off = 0;

   bn_lm_keep( &lm, 0.5, 1, 2, keepX, NULL );
   for( int i = 0; i < 2 * 16; ++i )
      off += keepX[ i ] == 0;
   printf( "%d of 32 are switched off\n", off );

   return 0;
}
