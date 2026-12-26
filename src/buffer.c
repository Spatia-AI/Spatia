/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: buffer.c
 *
 */

/* The numbers stay in the memory of the library and a program in xDev holds
 * only their address.
 */
#include "spatia.h"
#include <stdlib.h>

real *bn_buffer_new( int n )
{
   return IIF( n > 0, calloc( ( size_t ) n, sizeof( real ) ), NULL );
}

void bn_buffer_free( real *buffer )
{
   free( buffer );
}

real bn_buffer_get( const real *buffer, int i )
{
   return buffer[ i ];
}

void bn_buffer_set( real *buffer, int i, real value )
{
   buffer[ i ] = value;
}
