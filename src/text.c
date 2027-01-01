/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: text.c
 *
 */

#include "spatia.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#undef REAL
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>

static UINT s_codePage;

static void restoreConsole( void )
{
   fflush( stdout );
   SetConsoleOutputCP( s_codePage );
}
#endif

void bn_text_console( void )
{
#ifdef _WIN32
   UINT page = GetConsoleOutputCP();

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

   if( text == NULL )
   {
      size_t size = strlen( argv[ index ] ) + 1;

      text = malloc( size );
      if( text )
         memcpy( text, argv[ index ], size );
   }

   return text;
}
