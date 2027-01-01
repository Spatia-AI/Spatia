/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: logo-spatia.c
 *
 */

/* This program draws the logo of Spatia with the xDev-SVG library.
 * https://github.com/xDev-Language/xDev-SVG
 */

/*
 * The logo honours Stefan Banach and his fixed point theorem, which says that a contraction
 * repeated again and again always comes to the same point, no matter where it starts.
 */

#include <math.h>
#include <stdio.h>

#include "xdev-svg.h"

/* The picture is a golden circle with dark dots, and SIZE is its diameter. */
#define SIZE       512
#define BACKGROUND "#AA892F"
#define COLOR      "#323232"

#define DEDICATION "In honour of Stefan Banach (1892-1945)"

/* The logo starts with a big ring of 53 dots, one for every year of Banach's
 * life. The first dot is the biggest and each next one is a little smaller.
 * RING is the radius of this ring and RING_START is the angle in degrees at
 * which the first dot lies.
 */
#define DOTS       53
#define RING       236.0
#define RING_START 63.0

/* The same ring is then drawn again and again, each time a bit smaller and
 * closer to the middle. It also turns by almost the distance between two dots,
 * and because a little is missing the dots line up in bent arms.
 */
#define RING_RATIO 0.905
#define RING_TURN  ( 360.0 / DOTS - 1.5 )

/* DOT tells how big the first dot is compared with its distance from the
 * middle. Dots with a radius below DOT_MIN are too small to see, so they are
 * not drawn.
 */
#define DOT        0.046
#define DOT_MIN    0.15

/* Draws ring after ring towards the middle and stops when even the biggest dot
 * of a ring would be too small to see.
 */
static void drawLogo( Svg *svg )
{
   double away = RING;
   double turn = RING_START;

   while( away * DOT >= DOT_MIN )
   {
      for( int i = 0; i < DOTS; ++i )
      {
         const double angle = ( turn + i * 360.0 / DOTS ) * PI / 180;
         const double r     = away * DOT * ( DOTS - i ) / DOTS;

         if( r >= DOT_MIN )
            SvgFilledCircle( svg, SIZE / 2.0 + away * cos( angle ), SIZE / 2.0 + away * sin( angle ), r, COLOR );
      }
      away *= RING_RATIO;
      turn += RING_TURN;
   }
}

/* Writes the logo to the file logo-spatia.svg. */
int main( void )
{
   Svg *svg;

   svg = SvgInit( "logo-spatia.svg", SIZE, SIZE, 0 );
   if( svg == NULL )
   {
      fprintf( stderr, "Cannot write %s\n", "logo-spatia.svg" );
      return 1;
   }

   SvgComment( svg, DEDICATION );
   SvgFilledCircle( svg, SIZE / 2.0, SIZE / 2.0, SIZE / 2.0, BACKGROUND );
   drawLogo( svg );

   SvgClose( svg );

   return 0;
}
