/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: text.c
 *
 */

/* A token is one byte of the file, so nothing is learned. */
#include "spatia.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
/* REAL is the name of our number type given to the compiler, and the Windows
 * headers may use this name in another way.
 */
#undef REAL
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>

static UINT s_codePage;    /* the code page of the console from before bn_text_console */

static void restoreConsole( void )
{
   /* The text still waiting to be printed is in UTF-8. */
   fflush( stdout );
   SetConsoleOutputCP( s_codePage );
}
#endif

void bn_text_console( void )
{
#ifdef _WIN32
   UINT page = GetConsoleOutputCP();

   /* The code page is 0 when the program has no console. After the first call
    * it is already CP_UTF8, so the second call does nothing.
    */
   if( page != 0 && page != CP_UTF8 && SetConsoleOutputCP( CP_UTF8 ) )
   {
      s_codePage = page;
      atexit( restoreConsole );
   }
#endif
}

unsigned char *bn_text_load( const char *file, long *count )
{
   FILE          *in = fopen( file, "rb" );
   unsigned char *tokens = NULL;
   long           size = 0;

   *count = 0;
   if( in == NULL )
      return NULL;

   if( fseek( in, 0, SEEK_END ) == 0 && ( size = ftell( in ) ) > 0 && fseek( in, 0, SEEK_SET ) == 0 )
   {
      tokens = malloc( ( size_t ) size );

      if( tokens && fread( tokens, 1, ( size_t ) size, in ) != ( size_t ) size )
      {
         free( tokens );
         tokens = NULL;
      }
   }
   fclose( in );

   if( tokens )
   {
      long kept = 0;

      /* A line that ends with CRLF is read as one that ends with LF. */
      for( long i = 0; i < size; ++i )
      {
         if( !( tokens[ i ] == '\r' && i + 1 < size && tokens[ i + 1 ] == '\n' ) )
            tokens[ kept++ ] = tokens[ i ];
      }
      *count = kept;
   }

   return tokens;
}

char *bn_text_argument( int argc, char **argv, int index )
{
   char *text = NULL;

   if( index < 0 || index >= argc )
      return NULL;

#ifdef _WIN32
   {
      /* Windows gives argv in the code page of the system, which is 1250 in
       * Poland, but the model is trained on UTF-8. The full text of the
       * arguments is only in the command line, in UTF-16.
       */
      int       count = 0;
      wchar_t **wide = CommandLineToArgvW( GetCommandLineW(), &count );

      if( wide && count == argc )
      {
         int size = WideCharToMultiByte( CP_UTF8, 0, wide[ index ], -1, NULL, 0, NULL, NULL );

         if( size > 0 && ( text = malloc( ( size_t ) size ) ) != NULL &&
             WideCharToMultiByte( CP_UTF8, 0, wide[ index ], -1, text, size, NULL, NULL ) != size )
         {
            free( text );
            text = NULL;
         }
      }
      if( wide )
         LocalFree( wide );
   }
#endif

   /* Outside Windows argv is already in the encoding of the terminal, which is
    * usually UTF-8.
    */
   if( text == NULL )
   {
      size_t size = strlen( argv[ index ] ) + 1;

      text = malloc( size );
      if( text )
         memcpy( text, argv[ index ], size );
   }

   return text;
}
