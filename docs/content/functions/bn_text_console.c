/*
 * $DOC$
 *
 * $NAME$
 * bn_text_console
 *
 * $RETURNS$
 * bn_text_console() returns no value.
 *
 * $DESCRIPTION$
 * bn_text_console() makes the console of Windows show texts in UTF-8, so Polish and other letters written with `printf()` come out right. When the program ends, the console gets back its previous setting.
 *
 * Call it once at the start of a program that prints texts of a model. On other systems, and when the console already shows UTF-8, the function does nothing.
 *
 * $SEEALSO$
 * bn_text_argument, bn_print_run
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_text_console();
   printf( "Zażółć gęślą jaźń\n" );

   return 0;
}
