/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_layers
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 *
 * $RETURNS$
 * bn_lm_layers() returns the number of layers, at least 1.
 *
 * $DESCRIPTION$
 * bn_lm_layers() tells how many recurrent layers stand one above another. In `lm.layers` both 0 and 1 mean one layer, so a program should ask this function and not read the field.
 *
 * The number is needed with bn_lm_gates() and bn_lm_norm_group(), which count through all the layers.
 *
 * $SEEALSO$
 * bn_lm_size, bn_lm_gates, bn_lm_norm_group
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_lm lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4, .layers = 3 };

   printf( "%d layers\n", bn_lm_layers( &lm ) );

   return 0;
}
