/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_free
 *
 * $ARGUMENTS$
 * `trainer` - a trainer made by bn_lm_trainer_new(), or `NULL`.
 *
 * $RETURNS$
 * bn_lm_trainer_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_trainer_free() releases a trainer. The parameters belong to the program and stay, so the trained model can still be used and saved. With `NULL` the function does nothing.
 *
 * To go on with the training another day, call bn_lm_trainer_save() first.
 *
 * $SEEALSO$
 * bn_lm_trainer_new, bn_lm_trainer_save, bn_lm_save
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_lm          lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_lm_setup    setup = { .L = 16, .batch = 4, .steps = 100, .lr = 0.01, .clip = 1 };
   bn_lm_trainer *trainer = bn_lm_trainer_new( &lm, &setup );

   bn_lm_trainer_free( trainer );

   return 0;
}
