/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: file.c
 *
 */

/* The data is first written to the temporary file file.tmp, so the previous
 * file is not destroyed when the saving is interrupted.
 */
#include "spatia.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define REPLACE_TRIES 20   /* on Windows, tries to replace a file that another program holds open */
#define REPLACE_WAIT  50   /* milliseconds between the tries */

/* The previous file is replaced in one step, so there is no moment without any
 * file. On Windows rename does not replace an existing file.
 *
 * On Windows a file cannot be replaced while another program holds it open,
 * which an antivirus or a backup does for a moment. A training of many hours
 * must not end because of that, so the replacing is tried again for about a
 * second.
 */
static int replaceFile( const char *temp, const char *file )
{
#ifdef _WIN32
   for( int i = 0; i < REPLACE_TRIES; ++i )
   {
      if( i > 0 )
         Sleep( REPLACE_WAIT );
      if( MoveFileExA( temp, file, MOVEFILE_REPLACE_EXISTING ) != 0 )
         return 1;
   }

   return 0;
#else
   return rename( temp, file ) == 0;
#endif
}

FILE *bn_temp_open( const char *file, char **temp )
{
   size_t length = strlen( file );
   FILE  *out = NULL;

   *temp = malloc( length + 5 );
   if( *temp )
   {
      memcpy( *temp, file, length );
      memcpy( *temp + length, ".tmp", 5 );
      out = fopen( *temp, "wb" );
      if( out == NULL )
      {
         free( *temp );
         *temp = NULL;
      }
   }

   return out;
}

int bn_temp_close( FILE *out, const char *file, char *temp, int ok )
{
   if( fclose( out ) != 0 )
      ok = 0;

   if( ok )
      ok = replaceFile( temp, file );
   else
      remove( temp );

   free( temp );

   return ok;
}
