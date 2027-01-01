/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_run_new
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network. The run keeps this pointer, so the structure has to live as long as the run.
 * `maxL` - the greatest number of steps in one window.
 *
 * $RETURNS$
 * bn_rnn_run_new() returns the new run. It never returns `NULL`, because without memory the program ends, as in bn_alloc().
 *
 * $DESCRIPTION$
 * bn_rnn_run_new() makes the buffers in which bn_rnn_forward() leaves everything that bn_rnn_backward() needs later: the states, the gates and the proposals of every step. One run serves for any number of windows.
 *
 * The parameters are not kept in the run. Several threads can share the same parameters, but each of them needs a run of its own.
 *
 * $SEEALSO$
 * bn_rnn_run_free, bn_rnn_forward, bn_rnn_backward
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_rnn      net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };
   bn_rnn_run *run = bn_rnn_run_new( &net, 16 );

   printf( "The run is ready\n" );
   bn_rnn_run_free( run );

   return 0;
}
