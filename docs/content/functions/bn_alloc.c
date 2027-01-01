/*
 * $DOC$
 *
 * $NAME$
 * bn_alloc
 *
 * $ARGUMENTS$
 * `count` - the number of elements.
 * `size` - the size of one element in bytes.
 *
 * $RETURNS$
 * bn_alloc() returns a pointer to the memory, filled with zeros. It never returns `NULL`. The program releases the memory with `free()`.
 *
 * $DESCRIPTION$
 * bn_alloc() is a `calloc()` that does not have to be checked. When there is not enough memory, it prints how many bytes were needed to `stderr` and ends the program with the code 1.
 *
 * The library uses it for its own buffers, and it is handy for the parameters and the gradient of a model, without which a program cannot go on anyway. When `count` or `size` is 0, a small piece of memory is still returned.
 *
 * $NOTES$
 * A program that must not end without memory, for example one with a window, should use `malloc()` or bn_buffer_new() and check the result.
 *
 * $SEEALSO$
 * bn_buffer_new, bn_lm_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   real *x = bn_alloc( 4, sizeof( real ) );

   printf( "%g\n", ( double ) x[ 3 ] );
   free( x );

   return 0;
}
