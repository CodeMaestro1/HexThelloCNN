#ifndef CLIENT_H
#define CLIENT_H

#include "global.h"
#include "board.h"
#include "move.h"

typedef struct {
    Move move;
    int quickScore;
} ScoredMove;

int quickMoveScore(Position *pos, Move *m);
void collectLegalMoves(Position *pos, ScoredMove *moves, int *moveCount);
int evaluatePosition(Position *pos, int color);

#endif // CLIENT_H