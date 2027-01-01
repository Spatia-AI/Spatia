/*
 * $DOC$
 *
 * $NAME$
 * bn_code
 *
 * $RETURNS$
 * bn_code() returns a short SHA-256 sum of the source code as text, or `unknown` when the library was built without it. The text belongs to the library and is not released.
 *
 * $DESCRIPTION$
 * bn_code() tells from which code the library was built. Two programs that give the same sum were built from the same sources. This is useful next to the results of a measurement, when it has to be known later which code gave them.
 *
 * bn_built() gives the time of the building, and bn_print_run() prints both.
 *
 * $SEEALSO$
 * bn_built, bn_print_run
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   printf( "Code %s\n", bn_code() );

   return 0;
}
