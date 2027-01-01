/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_load
 *
 * $ARGUMENTS$
 * `lm` - the structure that receives the sizes of the model. It is filled only when the whole model has been read.
 * `file` - the name of a file written by bn_lm_save() or bn_lm_save_packed().
 *
 * $RETURNS$
 * bn_lm_load() returns a pointer to the parameters of the model, bn_lm_size() numbers of the type `real`. The program releases them with `free()`.
 *
 * It returns `NULL` when the file cannot be opened, is not a model, is damaged or has a wrong length, and when there is not enough memory. `lm` is then left as it was.
 *
 * $DESCRIPTION$
 * bn_lm_load() reads a trained model from a file. A model in memory has two parts, and nearly all functions of the group Language model take both of them: `lm` holds the sizes, such as the number of tokens and of layers, and the returned parameters are what the model has learned.
 *
 * The function recognizes a packed model by itself and turns its weights of 8 or 16 bits back into numbers of the type `real`. The model then takes as much memory as one that was never packed. bn_lm_small_load() reads the same file and keeps the weights packed in memory.
 *
 * The file holds no dictionary. Load the dictionary with which the model was trained with bn_tok_load(), and check that bn_tok_vocab() gives the same number as `lm.V`.
 *
 * $NOTES$
 * A model that is not packed is read only by a library built with the same `REAL` as the one that wrote it. A packed model is read by both.
 *
 * The program has to be compiled with the same `REAL` as the library, for example with `-DREAL=float`. The example checks this with bn_real_size().
 *
 * $SEEALSO$
 * bn_lm_save, bn_lm_save_packed, bn_lm_small_load, bn_lm_size, bn_tok_load
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( int argc, char **argv )
{
   bn_lm lm;
   real *p;

   if( argc < 2 || bn_real_size() != ( int ) sizeof( real ) )
   {
      printf( "Give the file of a model, and build with the REAL of the library\n" );
      return 1;
   }

   p = bn_lm_load( &lm, argv[ 1 ] );
   if( p == NULL )
   {
      printf( "Wrong file of a model: %s\n", argv[ 1 ] );
      return 1;
   }

   printf( "Tokens:     %d\n", lm.V );
   printf( "Layers:     %d\n", bn_lm_layers( &lm ) );
   printf( "Parameters: %lld\n", ( long long ) bn_lm_size( &lm ) );

   free( p );

   return 0;
}
