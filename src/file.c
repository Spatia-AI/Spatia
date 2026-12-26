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

/* The previous file is replaced in one step, so there is no moment without any
 * file. On Windows rename does not replace an existing file.
 */
static int replaceFile( const char *temp, const char *file )
{
#ifdef _WIN32
   return MoveFileExA( temp, file, MOVEFILE_REPLACE_EXISTING ) != 0;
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
