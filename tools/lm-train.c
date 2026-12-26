/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-train.c
 *
 */

/* Trains a language model on a text file and saves it.
 *
 *    bin/lm-train text model size steps [seed [rate [dictionary [window [batch [dropout [decay]]]]]]]
 *
 * The size is given as r1:GROUPS:D:HEAD. The state then has GROUPS groups of 8
 * neurons, a token is turned into D numbers and the readout goes through HEAD
 * tanh neurons. With r1n in place of r1 LayerNorm is added before O. The model
 * r1-512-s1 has the size r1:31:32:64 with a dictionary of 512 tokens. A model
 * whose training would take more than 4 GB of memory is refused.
 *
 * With a fifth number, r1:GROUPS:D:HEAD:REACH, a group reads only the REACH
 * groups right before it. Without it, or with 0, a group reads all earlier
 * groups.
 *
 * The number of tokens comes from the dictionary, which is a file made by
 * bn_tok_save, and without it a token is one byte. A minus in place of any of
 * the last seven arguments gives its default, which is seed 1, rate 0.002, no
 * dictionary, a window of 64 tokens, a batch of 16 windows, no dropout and no
 * weight decay. The decay is that of AdamW, see bn_adam_step.
 *
 * Next to the model the file model.state keeps the state of training. When
 * training is stopped, it goes on from the last save after the program is
 * started again with the same arguments, and the result is the same as without
 * the break. To start from scratch the file is removed or another name of the
 * model is given.
 *
 * The program does not score the model. The loss it prints comes from the
 * windows it has just learned from.
 *
 * Built with BN_CUDA, which make cuda does, the program is bin/lm-train-cuda.
 * The windows of every step are then computed on a graphics card by
 * cuda/lm-train.cu and the rest of training stays on the processor. Before
 * training one batch is computed both on the card and on the processor, and
 * the program stops when their gradients differ too much.
 */

#include "spatia.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef BN_CUDA
/* In cuda/lm-train.cu. */
void  *bn_cuda_new( const bn_lm *lm, int L, int batch, double drop );
double bn_cuda_batch( void *cargo, const real *p, const bn_token *ids, const long *at, int batch, int L,
                      real *grad );
int    bn_cuda_check( void *cargo, const bn_lm *lm, const real *p, const bn_token *ids, long count );
void   bn_cuda_free( void *cargo );
#endif

#define LENGTH       64      /* predictions in a window by default */
#define BATCH        16      /* windows in a step by default */
#define RATE         0.002
#define CLIP         1.0
#define LIMIT        0.9     /* limit of the L2 norm of every W_j */
#define MEMORY       8       /* a gate starts from g = 1 - 1/MEMORY */
#define GROUP_H      8       /* neurons in a group */
#define REPORT       100     /* a line on the screen every so many steps */
#define SAVE         1000    /* the model and the state of training are saved every so many steps */
#define SAVE_SECONDS 60      /* and at least this often */
#define STATE_END    ".state"
#define MOST_GROUPS  5792    /* with more groups the number of the weights between them does not fit in int */
#define MOST_SIZE    2.0e9   /* the number of parameters is an int */
#define MOST_MEMORY  4.0e9   /* bytes of memory for training */

/* The argument with the number index, or NULL when it is missing or a minus,
 * which both mean the default.
 */
static const char *given( int argc, char **argv, int index )
{
   if( index >= argc || strcmp( argv[ index ], "-" ) == 0 )
      return NULL;

   return argv[ index ];
}

int main( int argc, char **argv )
{
   bn_lm          lm;
   bn_lm_setup    setup = { LENGTH, BATCH, 0, RATE, CLIP, 0, 0 };
   bn_lm_trainer *trainer;
   bn_rng         start;
   bn_rng         data;
   bn_token      *ids;
   real          *p;
   char          *state;
   const char    *dictionary = given( argc, argv, 7 );
   long           count;
   long           predicted;
   int            vocab;
   long           seed = 1;
   long           done;
   int            loaded;
   int            groups;
   int            D;
   int            head;
   int            reach = 0;
   char           rest;
   double         need;
   double         memory;
   double         sum = 0;
   int            summed = 0;
   time_t         saved = time( NULL );
#ifdef BN_CUDA
   time_t         started = time( NULL );   /* clock counts only the processor, so the card uses the clock time */
   void          *cuda;
#else
   clock_t        begin = clock();
#endif

   if( argc < 5 || argc > 12 )
   {
      printf( "lm-train text model size steps [seed [rate [dictionary [window [batch [dropout [decay]]]]]]]\n"
              "   size: r1:GROUPS:D:HEAD with GROUPS x 8 neurons, D numbers for a token and HEAD neurons\n"
              "         in the readout, for example r1:31:32:64, and r1n:GROUPS:D:HEAD adds LayerNorm\n"
              "         r1:GROUPS:D:HEAD:REACH: a group reads only the REACH groups right before it\n"
              "   dictionary: a file made by bn_tok_save, without it a token is a byte\n"
              "   a minus gives the default: seed 1, rate 0.002, no dictionary, window 64, batch 16, dropout 0,\n"
              "             decay 0\n"
              "   dropout: from 0 to 0.9\n"
              "   decay: weight decay of AdamW, from 0 up, for example 0.1\n" );
      return 1;
   }

   if( sscanf( argv[ 3 ], "r1:%d:%d:%d%c", &groups, &D, &head, &rest ) != 3 &&
       sscanf( argv[ 3 ], "r1n:%d:%d:%d%c", &groups, &D, &head, &rest ) != 3 &&
       sscanf( argv[ 3 ], "r1:%d:%d:%d:%d%c", &groups, &D, &head, &reach, &rest ) != 4 &&
       sscanf( argv[ 3 ], "r1n:%d:%d:%d:%d%c", &groups, &D, &head, &reach, &rest ) != 4 )
   {
      printf( "Unknown size: %s\n", argv[ 3 ] );
      return 1;
   }
   if( groups < 1 || groups > MOST_GROUPS || D < 1 || head < 1 || reach < 0 )
   {
      printf( "r1:GROUPS:D:HEAD needs from 1 to %d groups, D and HEAD of at least 1, and REACH not below 0\n",
              MOST_GROUPS );
      return 1;
   }
   /* A reach that covers all earlier groups is the same model as without it. */
   if( reach >= groups - 1 )
      reach = 0;

   setup.steps = atol( argv[ 4 ] );
   if( given( argc, argv, 5 ) )
      seed = atol( argv[ 5 ] );
   if( given( argc, argv, 6 ) )
      setup.lr = atof( argv[ 6 ] );
   if( given( argc, argv, 8 ) )
      setup.L = atoi( argv[ 8 ] );
   if( given( argc, argv, 9 ) )
      setup.batch = atoi( argv[ 9 ] );
   if( given( argc, argv, 10 ) )
      setup.drop = atof( argv[ 10 ] );
   if( given( argc, argv, 11 ) )
      setup.decay = atof( argv[ 11 ] );
   if( setup.steps < 1 || setup.lr <= 0 || setup.L < 1 || setup.batch < 1 || setup.drop < 0 || setup.drop > 0.9 ||
       setup.decay < 0 || setup.lr * setup.decay >= 1 )
   {
      printf( "The steps, the rate, the window and the batch have to be above 0, the dropout from 0 to 0.9\n"
              "and the decay from 0 up, with rate x decay below 1\n" );
      return 1;
   }

   ids = bn_text_tokens( argv[ 1 ], dictionary, &count, &predicted, &vocab );
   if( ids == NULL || count <= setup.L )
   {
      printf( "Cannot read the text or the dictionary, or the text is too short: %s\n", argv[ 1 ] );
      return 1;
   }

   lm.V      = vocab;
   lm.D      = D;
   lm.H      = groups * GROUP_H;
   lm.limit  = LIMIT;
   lm.memory = MEMORY;
   lm.groups = groups;
   lm.head   = head;
   lm.lnorm  = strncmp( argv[ 3 ], "r1n:", 4 ) == 0;
   lm.reach  = reach;

   /* The library counts the parameters in int, so their number is estimated
    * here with a margin first.
    */
   {
      double H = lm.H;
      double V = lm.V;

      need = IIF( reach > 0, H * reach * GROUP_H, H * H / 2 ) + H * ( 2.0 * D + 2 * GROUP_H ) + V * D +
             head * ( H + V + 1 ) + V + 2.0 * head * lm.lnorm;
   }
   if( need > MOST_SIZE )
   {
      printf( "The model is too big, about %.0f parameters. The library counts them in int, which holds about 2 billion\n",
              need );
      return 1;
   }

   /* Training keeps the weights, two buffers of Adam and the gradient, and with
    * OpenMP every window of a batch has its own gradient too. The text and the
    * buffers of the windows are not counted.
    */
   memory = ( 4.0 + setup.batch ) * bn_lm_size( &lm ) * sizeof( real );
   if( memory > MOST_MEMORY )
   {
      printf( "Training would take up to %.1f GB of memory, and the limit is %.0f GB\n", memory / 1e9, MOST_MEMORY / 1e9 );
      return 1;
   }

   state = bn_alloc( strlen( argv[ 2 ] ) + sizeof( STATE_END ), 1 );
   strcpy( state, argv[ 2 ] );
   strcat( state, STATE_END );

   p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   bn_rng_seed( &start, ( uint64_t )( 4000 + seed ) );
   bn_rng_seed( &data, ( uint64_t )( 1000 + seed ) );
   bn_lm_init( &lm, &start, p );
   trainer = bn_lm_trainer_new( &lm, &setup );
   if( trainer == NULL )
   {
      printf( "Cannot start training with these settings\n" );
      return 1;
   }

   /* The state from the file takes the place of a fresh start, which means the
    * weights, Adam, the number of steps and the drawing of windows.
    */
   loaded = bn_lm_trainer_load( trainer, p, &data, seed, count, state );
   if( loaded < 0 )
   {
      printf( "The file %s is damaged or comes from training with other arguments.\n"
              "Remove it or give another name of the model\n", state );
      return 1;
   }
   done = bn_lm_trainer_done( trainer );

   bn_print_run();
   printf( "Model %s, %d parameters, up to %.0f MB of memory, text %ld tokens, dictionary %s, window %d, batch %d, rate %g, seed %ld, steps %ld\n",
           argv[ 3 ], bn_lm_size( &lm ), memory / 1e6, count, IIF( dictionary, dictionary, "none, a token is a byte" ),
           setup.L, setup.batch, setup.lr, seed, setup.steps );
   if( setup.drop > 0 )
      printf( "Dropout %g, the loss below is counted with it\n", setup.drop );
   if( setup.decay > 0 )
      printf( "Weight decay %g (AdamW)\n", setup.decay );
   if( loaded )
      printf( "Training goes on, %ld steps are already in the file %s\n", done, state );

#ifdef BN_CUDA
   cuda = bn_cuda_new( &lm, setup.L, setup.batch, setup.drop );
   if( cuda == NULL || !bn_cuda_check( cuda, &lm, p, ids, count ) )
      return 1;
   bn_lm_trainer_batch( trainer, bn_cuda_batch, cuda );
   started = time( NULL );
#endif

   if( done >= setup.steps )
      printf( "Training is finished and there is nothing to do\n" );
   else
      printf( "   step   loss of the training windows [%s]   time of this run [s]\n", IIF( dictionary, "bit/token", "bit/byte" ) );

   for( long step = done + 1; step <= setup.steps; ++step )
   {
      sum += bn_lm_trainer_step( trainer, p, ids, count, &data );
      ++summed;

      if( step % REPORT == 0 )
      {
#ifdef BN_CUDA
         printf( "%7ld   %8.4f   %8.1f\n", step, sum / summed, difftime( time( NULL ), started ) );
#else
         printf( "%7ld   %8.4f   %8.1f\n", step, sum / summed, ( double )( clock() - begin ) / CLOCKS_PER_SEC );
#endif
         fflush( stdout );
         sum = 0;
         summed = 0;
      }

      if( step % SAVE == 0 || step == setup.steps || difftime( time( NULL ), saved ) >= SAVE_SECONDS )
      {
         if( !bn_lm_save( &lm, p, argv[ 2 ] ) || !bn_lm_trainer_save( trainer, p, &data, seed, count, state ) )
         {
            printf( "Cannot save the model or the state of training: %s\n", argv[ 2 ] );
            return 1;
         }
         saved = time( NULL );

         if( step == setup.steps )
            printf( "Saved %s\n", argv[ 2 ] );
      }
   }

#ifdef BN_CUDA
   bn_cuda_free( cuda );
#endif
   bn_lm_trainer_free( trainer );
   free( state );
   free( p );
   free( ids );

   return 0;
}
