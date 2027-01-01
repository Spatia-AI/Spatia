/*
 * $DOC$
 *
 * $NAME$
 * bn_buffer_get
 *
 * $ARGUMENTS$
 * `buffer` - the buffer.
 * `i` - the place of the number, counted from 0.
 *
 * $RETURNS$
 * bn_buffer_get() returns the number in that place.
 *
 * $DESCRIPTION$
 * bn_buffer_get() reads one number of a buffer, the same as `buffer[ i ]` in C. It is meant for programs in other languages, for which the size of `real` would be a trouble.
 *
 * $NOTES$
 * The function does not check whether the place lies inside the buffer.
 *
 * $SEEALSO$
 * bn_buffer_set, bn_buffer_new
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real *buffer = bn_buffer_new( 3 );

   if( buffer == NULL )
      return 1;

   bn_buffer_set( buffer, 2, 0.25 );
   printf( "%g\n", ( double ) bn_buffer_get( buffer, 2 ) );
   bn_buffer_free( buffer );

   return 0;
}
