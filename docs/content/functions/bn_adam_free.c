/*
 * $DOC$
 *
 * $NAME$
 * bn_adam_free
 *
 * $ARGUMENTS$
 * `adam` - the state made by bn_adam_new(), or `NULL`.
 *
 * $RETURNS$
 * bn_adam_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_adam_free() releases the memory of the optimizer. The parameters belong to the program and are not touched. With `NULL` the function does nothing.
 *
 * $SEEALSO$
 * bn_adam_new
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_adam *adam = bn_adam_new( 100 );

   bn_adam_free( adam );

   return 0;
}
