/*
 * $DOC$
 *
 * $NAME$
 * bn_built
 *
 * $RETURNS$
 * bn_built() returns the date and the time as text, such as `2027-01-01 10:30`. The text belongs to the library and is not released.
 *
 * $DESCRIPTION$
 * bn_built() tells when the library was built. The time is that of the computer on which it was compiled. Together with bn_code() it tells two builds apart.
 *
 * $SEEALSO$
 * bn_code, bn_print_run
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   printf( "Built %s\n", bn_built() );

   return 0;
}
