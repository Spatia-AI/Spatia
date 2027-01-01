/*
 * $DOC$
 *
 * $NAME$
 * bn_print_run
 *
 * $RETURNS$
 * bn_print_run() returns no value.
 *
 * $DESCRIPTION$
 * bn_print_run() prints to the standard output one line that describes the run of a program: the version of Spatia, the code, the time of the building, the size of `real` in bytes and the present date. A library built with `THREADS=1` also gives the number of threads.
 *
 * It is meant for the beginning of a program that measures or trains, so that its printout tells how the results were made.
 *
 * $SEEALSO$
 * bn_code, bn_built, bn_real_size
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_print_run();

   return 0;
}
