/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_run_free
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new(), or `NULL`.
 *
 * $RETURNS$
 * bn_lm_run_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_run_free() releases the buffers of a run, also the state of the text that was being read. The model and its parameters stay. With `NULL` the function does nothing.
 *
 * $NOTES$
 * Pointers received from bn_lm_gates() and bn_lm_read() are no longer good after this call.
 *
 * $SEEALSO$
 * bn_lm_run_new
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_lm      lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_lm_run *run = bn_lm_run_new( &lm, 1 );

   bn_lm_run_free( run );

   return 0;
}
