/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: memory.c
 *
 */

#include "spatia.h"
#include <stdio.h>
#include <stdlib.h>

void *bn_alloc( size_t count, size_t size )
{
   void *memory = calloc( IIF( count, count, 1 ), IIF( size, size, 1 ) );

   if( memory == NULL )
   {
      fprintf( stderr, "Spatia: not enough memory for %.0f bytes\n", ( double ) count * ( double ) size );
      exit( 1 );
   }

   return memory;
}
