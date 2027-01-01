/*
 * $DOC$
 *
 * $NAME$
 * bn_buffer_free
 *
 * $ARGUMENTS$
 * `buffer` - a buffer made by bn_buffer_new(), or `NULL`.
 *
 * $RETURNS$
 * bn_buffer_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_buffer_free() releases a buffer. With `NULL` it does nothing.
 *
 * It also releases the parameters returned by bn_lm_load(), for a program in another language that has no `free()` of its own.
 *
 * $SEEALSO$
 * bn_buffer_new, bn_lm_load
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   real *buffer = bn_buffer_new( 3 );

   bn_buffer_free( buffer );

   return 0;
}
