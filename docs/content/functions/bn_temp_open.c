/*
 * $DOC$
 *
 * $NAME$
 * bn_temp_open
 *
 * $ARGUMENTS$
 * `file` - the name of the file to be saved.
 * `temp` - receives the name of the temporary file, which is `file` with `.tmp` at the end. It is given later to bn_temp_close().
 *
 * $RETURNS$
 * bn_temp_open() returns the temporary file, open for writing bytes, or `NULL` when it cannot be opened. `*temp` is then `NULL` too.
 *
 * $DESCRIPTION$
 * bn_temp_open() begins a safe saving of a file. The program writes to a temporary file, and bn_temp_close() puts it in place of the old one only when everything has been written. When the program is stopped in the middle, or the disk is full, the old file stays whole.
 *
 * The functions of the library that save models, dictionaries and the state of training work in this way.
 *
 * $SEEALSO$
 * bn_temp_close, bn_lm_save, bn_tok_save
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   char *temp;
   FILE *out = bn_temp_open( "example.txt", &temp );
   int   ok;

   if( out == NULL )
      return 1;

   ok = fprintf( out, "Spatia\n" ) > 0;
   ok = bn_temp_close( out, "example.txt", temp, ok );
   printf( "%s\n", ok ? "Saved" : "Not saved" );

   return 0;
}
