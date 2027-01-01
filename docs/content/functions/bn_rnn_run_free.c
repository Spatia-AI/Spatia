/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_run_free
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_rnn_run_new(), or `NULL`.
 *
 * $RETURNS$
 * bn_rnn_run_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_run_free() releases the buffers of a run. The sizes and the parameters of the network belong to the program and are not touched. With `NULL` the function does nothing.
 *
 * $SEEALSO$
 * bn_rnn_run_new
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_rnn      net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };
   bn_rnn_run *run = bn_rnn_run_new( &net, 16 );

   bn_rnn_run_free( run );

   return 0;
}
