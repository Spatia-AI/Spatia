/*
 * $DOC$
 *
 * $NAME$
 * bn_buffer_set
 *
 * $ARGUMENTS$
 * `buffer` - the buffer.
 * `i` - the place of the number, counted from 0.
 * `value` - the new number.
 *
 * $RETURNS$
 * bn_buffer_set() returns no value.
 *
 * $DESCRIPTION$
 * bn_buffer_set() writes one number to a buffer, the same as `buffer[ i ] = value` in C.
 *
 * $NOTES$
 * The function does not check whether the place lies inside the buffer.
 *
 * $SEEALSO$
 * bn_buffer_get, bn_buffer_new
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

   for( int i = 0; i < 3; ++i )
      bn_buffer_set( buffer, i, ( real ) i / 2 );
   printf( "%g\n", ( double ) bn_buffer_get( buffer, 2 ) );
   bn_buffer_free( buffer );

   return 0;
}
