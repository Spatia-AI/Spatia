/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_free
 *
 * $ARGUMENTS$
 * `s` - the model, or `NULL`.
 *
 * $RETURNS$
 * bn_lm_small_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_small_free() releases a packed model together with its state. With `NULL` the function does nothing.
 *
 * $SEEALSO$
 * bn_lm_small_load
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( int argc, char **argv )
{
   bn_lm_small *s = bn_lm_small_load( argc > 1 ? argv[ 1 ] : "example.model", NULL );

   printf( "%s\n", s ? "Loaded" : "Not loaded" );
   bn_lm_small_free( s );

   return 0;
}
