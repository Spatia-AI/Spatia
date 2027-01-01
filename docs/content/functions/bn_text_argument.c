/*
 * $DOC$
 *
 * $NAME$
 * bn_text_argument
 *
 * $ARGUMENTS$
 * `argc` - the number of arguments, from `main()`.
 * `argv` - the arguments, from `main()`.
 * `index` - the number of the argument, as in `argv`.
 *
 * $RETURNS$
 * bn_text_argument() returns a copy of the argument in UTF-8, or `NULL` when there is no such argument or not enough memory. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_text_argument() gives an argument with all its letters whole. On Windows `argv` comes in the code page of the system, and letters outside it are lost, while a model reads and writes UTF-8. The function takes the argument again from Windows itself. On other systems it copies `argv[ index ]`.
 *
 * Use it for a text that goes to the model, such as the beginning to be continued. Names of files for `fopen()` are taken straight from `argv`.
 *
 * $SEEALSO$
 * bn_text_console, bn_lm_reply
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( int argc, char **argv )
{
   char *text = bn_text_argument( argc, argv, 1 );

   bn_text_console();
   if( text )
      printf( "%s\n", text );
   free( text );

   return 0;
}
