/*
 * $DOC$
 *
 * $NAME$
 * bn_buffer_new
 *
 * $ARGUMENTS$
 * `n` - the number of elements.
 *
 * $RETURNS$
 * bn_buffer_new() returns a buffer of `n` numbers of the type `real`, all of them 0, or `NULL` when `n` is less than 1 or there is not enough memory.
 *
 * $DESCRIPTION$
 * bn_buffer_new() makes room for numbers of the type `real`. Unlike bn_alloc() it does not end the program without memory, so the result has to be checked.
 *
 * Together with bn_buffer_get() and bn_buffer_set() it lets a program hold parameters and probabilities without knowing whether `real` is `float` or `double`. This is useful when the library is called from another language than C.
 *
 * $SEEALSO$
 * bn_buffer_free, bn_buffer_get, bn_buffer_set, bn_alloc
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

   bn_buffer_set( buffer, 0, 1.5 );
   printf( "%g %g\n", ( double ) bn_buffer_get( buffer, 0 ), ( double ) bn_buffer_get( buffer, 1 ) );
   bn_buffer_free( buffer );

   return 0;
}
