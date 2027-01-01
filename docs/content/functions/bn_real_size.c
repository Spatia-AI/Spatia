/*
 * $DOC$
 *
 * $NAME$
 * bn_real_size
 *
 * $RETURNS$
 * bn_real_size() returns the number of bytes of one `real` in the library, 8 for `double` and 4 for `float`.
 *
 * $DESCRIPTION$
 * bn_real_size() tells with which `REAL` the library was built. The type `real` in the header depends on the options with which the program is compiled, and the compiler does not notice when they differ from those of the library. All numbers would then be read wrongly.
 *
 * A program can therefore compare bn_real_size() with its own `sizeof( real )` at the start. A model that is not packed also needs the same size, see bn_lm_load().
 *
 * $SEEALSO$
 * bn_lm_load, bn_print_run
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   if( bn_real_size() != ( int ) sizeof( real ) )
   {
      printf( "The program and the library were built with a different REAL\n" );
      return 1;
   }
   printf( "%d bytes\n", bn_real_size() );

   return 0;
}
