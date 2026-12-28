/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-tok.c
 *
 */

/* Makes a dictionary of tokens from a text file.
 *
 *    bin/lm-tok text dictionary tokens
 *
 * The dictionary is the BPE of bn_tok_train: the first 256 tokens are bytes
 * and every next one joins two neighbouring tokens that stand together most
 * often in the text, until there are as many tokens as asked. The file is
 * the one of bn_tok_save, which bin/lm-train and bin/lm-eval read.
 *
 * A model works only with the dictionary it was trained with, and the file of
 * a model keeps only the number of its tokens. So a dictionary that already
 * exists is not written over, and the printout gives its checksum, which can
 * be kept next to the models.
 *
 * The text is read as bin/lm-train reads it, with CRLF as LF. The printout
 * also gives the number of tokens of this text in the new dictionary.
 */

#include "spatia.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main( int argc, char **argv )
{
   unsigned char *text;
   bn_tok        *tok;
   bn_tok        *back;
   FILE          *old;
   int           *ids;
   char          *end;
   long           size;
   long           vocab;
   size_t         count = 0;
   int            rules;

   if( argc != 4 )
   {
      printf( "lm-tok text dictionary tokens\n"
              "   makes a dictionary with so many tokens from the text, from %d to %d\n"
              "   the dictionary is read by bin/lm-train and bin/lm-eval\n"
              "   a dictionary that already exists is not written over\n",
              BN_TOK_BYTES + 1, BN_TOK_MAX_VOCAB );
      return 1;
   }

   vocab = strtol( argv[ 3 ], &end, 10 );
   if( end == argv[ 3 ] || *end != 0 || vocab <= BN_TOK_BYTES || vocab > BN_TOK_MAX_VOCAB )
   {
      printf( "The number of tokens is a whole number from %d to %d: %s\n", BN_TOK_BYTES + 1, BN_TOK_MAX_VOCAB,
              argv[ 3 ] );
      return 1;
   }

   /* The models trained with a dictionary are lost when it is replaced by
    * another one, so the file is never written over.
    */
   old = fopen( argv[ 2 ], "rb" );
   if( old )
   {
      fclose( old );
      printf( "The dictionary %s already exists and is not written over, because the models trained\n"
              "with it work only with it. Give another name or remove the file\n", argv[ 2 ] );
      return 1;
   }

   text = bn_text_load( argv[ 1 ], &size );
   if( text == NULL )
   {
      printf( "Cannot read the text: %s\n", argv[ 1 ] );
      return 1;
   }

   bn_print_run();
   printf( "Learning %ld tokens from %s, %ld bytes. A large text can take minutes\n", vocab, argv[ 1 ], size );
   fflush( stdout );

   tok   = bn_tok_new();
   rules = IIF( tok, bn_tok_train( tok, text, ( size_t ) size, ( int ) vocab ), -1 );
   if( rules < 1 )
   {
      printf( "%s\n", IIF( rules < 0, "Not enough memory", "No two tokens stand together twice in the text" ) );
      return 1;
   }

   ids = bn_tok_encode( tok, text, ( size_t ) size, &count );
   if( ids == NULL || count == 0 )
   {
      printf( "Not enough memory\n" );
      return 1;
   }

   /* The file is read back, so what is printed is what a model will get. */
   back = bn_tok_new();
   if( !bn_tok_save( tok, argv[ 2 ] ) || back == NULL || !bn_tok_load( back, argv[ 2 ] ) ||
       bn_tok_vocab( back ) != bn_tok_vocab( tok ) || bn_tok_checksum( back ) != bn_tok_checksum( tok ) )
   {
      printf( "Cannot write or read back %s\n", argv[ 2 ] );
      return 1;
   }

   printf( "Saved %s\n", argv[ 2 ] );
   printf( "   tokens               %d, which is %d bytes and %d rules\n", bn_tok_vocab( tok ), BN_TOK_BYTES, rules );
   if( bn_tok_vocab( tok ) < vocab )
      printf( "                        fewer than asked, because no more tokens stand together twice\n" );
   printf( "   tokens of the text   %ld, which is %.3f bytes for a token\n", ( long ) count,
           ( double ) size / ( double ) count );
   printf( "   checksum             %016" PRIx64 "\n", bn_tok_checksum( tok ) );
   printf( "Keep this file with the models trained with it\n" );

   bn_tok_free( back );
   bn_tok_free( tok );
   free( ids );
   free( text );

   return 0;
}
