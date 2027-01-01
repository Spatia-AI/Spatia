/*
 * $DOC$
 *
 * $NAME$
 * bn_temp_close
 *
 * $ARGUMENTS$
 * `out` - the file opened by bn_temp_open().
 * `file` - the name of the file to be saved, the same as in bn_temp_open().
 * `temp` - the name of the temporary file received from bn_temp_open().
 * `ok` - 1 when everything was written, and 0 when the writing failed.
 *
 * $RETURNS$
 * bn_temp_close() returns 1 when the new file is in place, and 0 when the old one was left.
 *
 * $DESCRIPTION$
 * bn_temp_close() ends the saving begun by bn_temp_open(). It closes the temporary file, and when `ok` is 1 and the closing succeeds, it replaces `file` with it in one step. Otherwise it removes the temporary file.
 *
 * On Windows another program, such as an antivirus, may hold the file for a moment, so the replacing is tried up to 20 times, every 50 milliseconds.
 *
 * $NOTES$
 * The function releases `temp`, so the program must not use or release it afterwards.
 *
 * When the replacing does not succeed, the temporary file, named as `file` with `.tmp` at the end, stays on the disk.
 *
 * $SEEALSO$
 * bn_temp_open
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   char *temp;
   FILE *out = bn_temp_open( "example.txt", &temp );

   if( out == NULL )
      return 1;

   if( !bn_temp_close( out, "example.txt", temp, fputs( "Spatia\n", out ) >= 0 ) )
      printf( "The old file was left\n" );

   return 0;
}
