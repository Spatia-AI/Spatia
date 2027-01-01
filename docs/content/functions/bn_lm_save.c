/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_save
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `file` - the name of the file.
 *
 * $RETURNS$
 * bn_lm_save() returns 1 when the model was saved, and 0 when it was not. The previous file is then left as it was.
 *
 * $DESCRIPTION$
 * bn_lm_save() writes the sizes and all the parameters of a model to one file, which bn_lm_load() reads. Nothing is rounded, so the loaded model is exactly the same.
 *
 * bn_lm_save_packed() writes a much smaller file with rounded weights. Keep the exact one too if the model is to be trained further. The dictionary is a separate file, written by bn_tok_save().
 *
 * $NOTES$
 * The file can be read only by a library built with the same `REAL`.
 *
 * $SEEALSO$
 * bn_lm_load, bn_lm_save_packed, bn_tok_save, bn_lm_trainer_save
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm  lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng rng;
   real  *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   printf( "%s\n", bn_lm_save( &lm, p, "example.model" ) ? "Saved" : "Not saved" );
   free( p );

   return 0;
}
