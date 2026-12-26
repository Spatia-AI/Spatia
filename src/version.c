/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: version.c
 *
 */

#include "spatia.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef BN_CODE
#define BN_CODE "unknown"
#endif

const char *bn_code( void )
{
   return BN_CODE;
}

/* __DATE__ is written as "Dec 26 2026" and __TIME__ as "20:14:05". */
const char *bn_built( void )
{
   static const char months[] = "JanFebMarAprMayJunJulAugSepOctNovDec";
   static char       built[ 24 ];
   const char       *date = __DATE__;
   const char       *clock = __TIME__;
   int               month = 0;

   for( int i = 0; i < 12; ++i )
   {
      if( strncmp( date, months + 3 * i, 3 ) == 0 )
         month = i + 1;
   }
   snprintf( built, sizeof( built ), "%.4s-%02d-%c%c %.5s", date + 7, month, IIF( date[ 4 ] == ' ', '0', date[ 4 ] ),
             date[ 5 ], clock );

   return built;
}

void bn_print_run( void )
{
   char       date[ 32 ] = "unknown date";
   time_t     now = time( NULL );
   struct tm *local = localtime( &now );

   if( local )
      strftime( date, sizeof( date ), "%Y-%m-%d %H:%M", local );

#ifdef _OPENMP
   printf( "Spatia %s, code %s, built %s, real %d bytes, threads %d, %s\n", SPATIA_VERSION, bn_code(), bn_built(),
           bn_real_size(), omp_get_max_threads(), date );
#else
   printf( "Spatia %s, code %s, built %s, real %d bytes, %s\n", SPATIA_VERSION, bn_code(), bn_built(), bn_real_size(),
           date );
#endif
}
