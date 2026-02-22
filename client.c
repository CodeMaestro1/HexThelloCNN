#include "global.h"
#include "board.h"
#include "move.h"
#include "comm.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <ctype.h>
#include <unistd.h>
#include <getopt.h>
#include <stdint.h>
#include "client.h"

/**********************************************************/
Position gamePosition; // Position we are going to use

Move moveReceived; // temporary move to retrieve opponent's choice
Move myMove;       // move to save our choice and send it to the server

char myColor; // to store our color
int mySocket; // our socket
char msg;     // used to store the received message

char *agentName = "Rookie"; // default name.. change it! keep in mind MAX_NAME_LENGTH

char *ip = "127.0.0.1"; // default ip (local machine)
/**********************************************************/

static int g_stochastic = 0;
static uint32_t g_rng_state = 0x12345678u;

static uint32_t xorshift32(void)
{
    uint32_t x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_state = x;
    return x;
}

static void rng_seed(uint32_t seed)
{
    g_rng_state = (seed == 0u) ? 0xA341316Cu : seed;
    // warm up
    for (int i = 0; i < 8; i++)
        (void)xorshift32();
}

/************************************Define the functions we will use */

// Transposition Table Entry
typedef struct
{
    uint64_t hash;
    int depth;
    int score;
    int flag; // 0: exact, 1: lower bound, 2: upper bound
} TranspositionEntry;

#define TT_SIZE 1000003 // Prime size for transposition table
TranspositionEntry transpositionTable[TT_SIZE];

// Zobrist Hashing Table
uint64_t zobristTable[ARRAY_BOARD_SIZE][ARRAY_BOARD_SIZE][OUT_OF_BOUND + 1]; // tile states 0..OUT_OF_BOUND

void initZobrist()
{
    srand(42); // Seed for reproducibility
    for (int i = 0; i < ARRAY_BOARD_SIZE; i++)
    {
        for (int j = 0; j < ARRAY_BOARD_SIZE; j++)
        {
            for (int k = 0; k < (OUT_OF_BOUND + 1); k++)
            {
                zobristTable[i][j][k] = ((uint64_t)rand() << 32) | rand();
            }
        }
    }
}

uint64_t computeHash(Position *pos)
{
    uint64_t hash = 0;
    for (int i = 0; i < ARRAY_BOARD_SIZE; i++)
    {
        for (int j = 0; j < ARRAY_BOARD_SIZE; j++)
        {
            int piece = (unsigned char)pos->board[i][j];
            if (piece < 0)
                piece = 0;
            if (piece > OUT_OF_BOUND)
                piece = OUT_OF_BOUND;
            hash ^= zobristTable[i][j][piece];
        }
    }
    int turn = (unsigned char)pos->turn;
    if (turn < 0)
        turn = 0;
    if (turn > OUT_OF_BOUND)
        turn = OUT_OF_BOUND;
    hash ^= zobristTable[0][0][turn]; // Hash current turn
    return hash;
}

int evaluatePosition(Position *position, int color)
{
    int score = 0;
    int opponentColor = getOtherSide(color);
    const int size = ARRAY_BOARD_SIZE;
    static int isCorner[ARRAY_BOARD_SIZE][ARRAY_BOARD_SIZE] = {0};
    static int initialized = 0;
    if (!initialized)
    {
        const int corners[4][2] = {{3, 6}, {3, 0}, {0, 6}, {6, 0}};
        for (int c = 0; c < 4; c++)
        {
            int i = corners[c][0], j = corners[c][1];
            isCorner[i][j] = 1;
        }
        initialized = 1;
    }

    // Hexagonal neighbors (adjust based on actual HexThello layout)
    const int offsets[6][2] = {{-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}};

    int myPieces = 0, oppPieces = 0;
    int playerMobility = 0, oppMobility = 0;
    int cornerScore = 0;

    for (int i = 0; i < size; i++)
    {
        for (int j = 0; j < size; j++)
        {
            char cell = position->board[i][j];
            if (cell == color)
            {
                myPieces++;
                score += 2;
            }
            else if (cell == opponentColor)
            {
                oppPieces++;
                score -= 1;
            }

            // Bonus for edge control
            if (i == 0 || i == size - 1 || j == 0 || j == size - 1)
            {
                if (cell == color)
                    score += 10; // Bonus for occupying an edge
                else if (cell == opponentColor)
                    score -= 5; // Penalty for opponent occupying an edge
            }

            // Mobility evaluation for empty cells around
            if (cell == EMPTY)
            {
                int hasPlayer = 0, hasOpp = 0;
                for (int k = 0; k < 6; k++)
                {
                    int ni = i + offsets[k][0], nj = j + offsets[k][1];
                    if (ni >= 0 && ni < size && nj >= 0 && nj < size)
                    {
                        char neighbor = position->board[ni][nj];
                        if (neighbor == color)
                            hasPlayer = 1;
                        else if (neighbor == opponentColor)
                            hasOpp = 1;
                    }
                }
                playerMobility += hasPlayer;
                oppMobility += hasOpp;
            }

            // Corner bonus/penalty
            if (isCorner[i][j])
            {
                if (cell == color)
                    cornerScore += 15;
                else if (cell == opponentColor)
                    cornerScore -= 20;
            }
        }
    }

    score += (playerMobility - oppMobility) * 3;
    score += cornerScore;

    return score;
}

int quickMoveScore(Position *pos, Move *m)
{
    Position temp = *pos;
    doMove(&temp, m);
    int flipped = 0;
    for (int i = 0; i < ARRAY_BOARD_SIZE; i++)
    {
        for (int j = 0; j < ARRAY_BOARD_SIZE; j++)
        {
            if (pos->board[i][j] != m->color && temp.board[i][j] == m->color)
            {
                flipped++;
            }
        }
    }
    return flipped - 1; // Exclude the placed piece
}

void collectLegalMoves(Position *pos, ScoredMove *moves, int *moveCount)
{
    *moveCount = 0;
    for (int i = 0; i < ARRAY_BOARD_SIZE; i++)
    {
        for (int j = 0; j < ARRAY_BOARD_SIZE; j++)
        {
            if (pos->board[i][j] == EMPTY)
            {
                Move tempMove;
                tempMove.color = pos->turn;
                tempMove.tile[0] = i;
                tempMove.tile[1] = j;
                if (isLegalMove(pos, &tempMove))
                {
                    moves[*moveCount].move = tempMove;
                    moves[*moveCount].quickScore = quickMoveScore(pos, &tempMove);
                    (*moveCount)++;
                }
            }
        }
    }
}

int compareScoredMoves(const void *a, const void *b)
{
    return ((ScoredMove *)b)->quickScore - ((ScoredMove *)a)->quickScore;
}

int alphaBeta(Position position, int depth, int alpha, int beta, int maximizingPlayer, int color, uint64_t hash)
{
    // Transposition Table Lookup
    int index = hash % TT_SIZE;
    TranspositionEntry *entry = &transpositionTable[index];
    if (entry->hash == hash && entry->depth >= depth)
    {
        if (entry->flag == 0)
            return entry->score;
        else if (entry->flag == 1 && entry->score >= beta)
            return entry->score;
        else if (entry->flag == 2 && entry->score <= alpha)
            return entry->score;
    }

    if (depth == 0 || !canMove(&position, position.turn))
    {
        int eval = evaluatePosition(&position, color);
        return eval;
    }

    ScoredMove moves[ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE];
    int moveCount;
    collectLegalMoves(&position, moves, &moveCount);
    qsort(moves, moveCount, sizeof(ScoredMove), compareScoredMoves);

    int bestEval = maximizingPlayer ? -99999 : 99999;
    int originalAlpha = alpha;
    int originalBeta = beta;

    for (int i = 0; i < moveCount; i++)
    {
        Position newPos = position;
        doMove(&newPos, &moves[i].move);
        uint64_t newHash = hash ^ computeHash(&position) ^ computeHash(&newPos); // Update hash incrementally
        newPos.turn = getOtherSide(newPos.turn);
        int positionTurn = (unsigned char)position.turn;
        if (positionTurn < 0)
            positionTurn = 0;
        if (positionTurn > OUT_OF_BOUND)
            positionTurn = OUT_OF_BOUND;
        int newPosTurn = (unsigned char)newPos.turn;
        if (newPosTurn < 0)
            newPosTurn = 0;
        if (newPosTurn > OUT_OF_BOUND)
            newPosTurn = OUT_OF_BOUND;
        newHash ^= zobristTable[0][0][positionTurn] ^ zobristTable[0][0][newPosTurn];

        int eval = alphaBeta(newPos, depth - 1, alpha, beta, !maximizingPlayer, color, newHash);

        if (maximizingPlayer)
        {
            if (eval > bestEval)
                bestEval = eval;
            if (eval > alpha)
                alpha = eval;
        }
        else
        {
            if (eval < bestEval)
                bestEval = eval;
            if (eval < beta)
                beta = eval;
        }
        if (alpha >= beta)
            break;
    }

    // Transposition Table Store
    entry->hash = hash;
    entry->depth = depth;
    entry->score = bestEval;
    if (bestEval <= originalAlpha)
        entry->flag = 2;
    else if (bestEval >= originalBeta)
        entry->flag = 1;
    else
        entry->flag = 0;

    return bestEval;
}

int main(int argc, char **argv)
{
    int c;
    opterr = 0;
    initZobrist();

    while ((c = getopt(argc, argv, "i:p:hr")) != -1)
        switch (c)
        {
        case 'h':
            printf("[-i ip] [-p port] [-r (stochastic tie-break)]\n");
            return 0;
        case 'i':
            ip = optarg;
            break;
        case 'p':
            port = optarg;
            break;
        case 'r':
            g_stochastic = 1;
            break;
        case '?':
            if (optopt == 'i' || optopt == 'p')
                printf("Option -%c requires an argument.\n", (char)optopt);
            else if (isprint(optopt))
                printf("Unknown option -%c\n", (char)optopt);
            else
                printf("Unknown option character -%c\n", (char)optopt);
            return 1;
        default:
            return 1;
        }

    if (g_stochastic)
    {
        uint32_t seed = (uint32_t)time(NULL) ^ (uint32_t)getpid();
        rng_seed(seed);
        printf("[Rookie] stochastic tie-break enabled (seed=%u)\n", (unsigned int)seed);
    }

    connectToTarget(port, ip, &mySocket);

    /**********************************************************/

    while (1)
    {

        msg = recvMsg(mySocket);

        switch (msg)
        {
        case NM_REQUEST_NAME: // server asks for our name
            sendName(agentName, mySocket);
            break;

        case NM_NEW_POSITION: // server is trying to send us a new position
            getPosition(&gamePosition, mySocket);
            printPosition(&gamePosition);
            break;

        case NM_COLOR_W: // server informs us that we have WHITE color
            myColor = WHITE;
            break;

        case NM_COLOR_B: // server informs us that we have BLACK color
            myColor = BLACK;
            break;

        case NM_PREPARE_TO_RECEIVE_MOVE: // server informs us that he will now send us opponent's move
            getMove(&moveReceived, mySocket);
            moveReceived.color = getOtherSide(myColor);
            doMove(&gamePosition, &moveReceived); // play opponent's move on our position
            printPosition(&gamePosition);
            break;

        case NM_REQUEST_MOVE: // server requests our move
            myMove.color = myColor;

            if (!canMove(&gamePosition, myColor))
            {
                myMove.tile[0] = NULL_MOVE; // we have no move ..so send null move
            }
            else
            {

                /**********************************************************/
                // random player - not the most efficient implementation
                // replace this with your own code
                uint64_t currentHash = computeHash(&gamePosition);
                int bestScore = -99999;
                Move bestMove = {.color = myColor, .tile = {NULL_MOVE, NULL_MOVE}};
                ScoredMove possibleMoves[ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE];
                int moveCount = 0;
                collectLegalMoves(&gamePosition, possibleMoves, &moveCount);
                qsort(possibleMoves, moveCount, sizeof(ScoredMove), compareScoredMoves);

                // Iterative deepening with time constraint simulation
                for (int depth = 3; depth <= 7; depth++)
                { // Adjust max depth as needed
                    // Randomize ordering within equal quickScore groups (optional)
                    if (g_stochastic && moveCount > 1)
                    {
                        int start = 0;
                        while (start < moveCount)
                        {
                            int end = start + 1;
                            while (end < moveCount && possibleMoves[end].quickScore == possibleMoves[start].quickScore)
                            {
                                end++;
                            }
                            // Fisher-Yates shuffle within [start,end)
                            for (int k = end - 1; k > start; k--)
                            {
                                int j = start + (int)(xorshift32() % (uint32_t)(k - start + 1));
                                ScoredMove tmp = possibleMoves[k];
                                possibleMoves[k] = possibleMoves[j];
                                possibleMoves[j] = tmp;
                            }
                            start = end;
                        }
                    }

                    Move bestMoves[ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE];
                    int bestCount = 0;
                    for (int i = 0; i < moveCount; i++)
                    {
                        Position newPos = gamePosition;
                        doMove(&newPos, &possibleMoves[i].move);
                        newPos.turn = getOtherSide(newPos.turn);
                        uint64_t newHash = currentHash ^ computeHash(&gamePosition) ^ computeHash(&newPos);
                        int gameTurn = (unsigned char)gamePosition.turn;
                        if (gameTurn < 0)
                            gameTurn = 0;
                        if (gameTurn > OUT_OF_BOUND)
                            gameTurn = OUT_OF_BOUND;
                        int newTurn = (unsigned char)newPos.turn;
                        if (newTurn < 0)
                            newTurn = 0;
                        if (newTurn > OUT_OF_BOUND)
                            newTurn = OUT_OF_BOUND;
                        newHash ^= zobristTable[0][0][gameTurn] ^ zobristTable[0][0][newTurn];

                        int score = alphaBeta(newPos, depth, -99999, 99999, 0, myColor, newHash);
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestMove = possibleMoves[i].move;
                            bestMoves[0] = bestMove;
                            bestCount = 1;
                        }
                        else if (g_stochastic && score == bestScore)
                        {
                            if (bestCount < (ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE))
                            {
                                bestMoves[bestCount++] = possibleMoves[i].move;
                            }
                        }
                    }

                    if (g_stochastic && bestCount > 1)
                    {
                        int pick = (int)(xorshift32() % (uint32_t)bestCount);
                        bestMove = bestMoves[pick];
                    }
                }
                myMove = bestMove;
            }
            // end of random
            /**********************************************************/

            sendMove(&myMove, mySocket);    // send our move
            doMove(&gamePosition, &myMove); // play our move on our position
            printPosition(&gamePosition);
            break;

        case NM_QUIT: // server wants us to quit...we shall obey
            close(mySocket);
            return 0;
        }
    }

    return 0;
}
