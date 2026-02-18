// CNN-based HexThello client (scaffold)
//
// Goal: reuse existing comm.c protocol and board.c rules, but delegate policy/value
// evaluation to Python via pybind11 embedding.
//
// This file is intentionally not wired into the existing makefile yet.
// Build requirements (typical): Python dev headers + pybind11 + numpy.

extern "C"
{
#include "comm.h"
#include "board.h"
#include "global.h"
#include "move.h"
}

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string>
#include <time.h>

// NOTE: existing client.c uses getopt/unistd; this scaffold keeps it minimal.

#include <pybind11/embed.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

static bool env_bool(const char *name, bool def)
{
    const char *v = std::getenv(name);
    if (!v)
        return def;
    while (*v && isspace((unsigned char)*v))
        v++;
    if (*v == 0)
        return def;
    if (!strcasecmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcasecmp(v, "on"))
        return true;
    if (!strcasecmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off"))
        return false;
    return def;
}

static int env_int(const char *name, int def)
{
    const char *v = std::getenv(name);
    if (!v)
        return def;
    char *end = nullptr;
    long x = strtol(v, &end, 10);
    if (end == v)
        return def;
    return (int)x;
}

static float env_float(const char *name, float def)
{
    const char *v = std::getenv(name);
    if (!v)
        return def;
    char *end = nullptr;
    double x = strtod(v, &end);
    if (end == v)
        return def;
    return (float)x;
}

static uint64_t xorshift64(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static int count_empty(const Position &pos)
{
    int n = 0;
    for (int r = 0; r < ARRAY_BOARD_SIZE; r++)
    {
        for (int c = 0; c < ARRAY_BOARD_SIZE; c++)
        {
            if (pos.board[r][c] == EMPTY)
                n++;
        }
    }
    return n;
}

static Move heuristic_move_material(const Position &pos, char myColor, uint64_t *rng_state)
{
    Move best;
    best.color = myColor;
    best.tile[0] = NULL_MOVE;
    best.tile[1] = 0;

    int best_score = -2147483647;
    int found = 0;

    const int other = (myColor == WHITE) ? BLACK : WHITE;

    for (int r = 0; r < ARRAY_BOARD_SIZE; r++)
    {
        for (int c = 0; c < ARRAY_BOARD_SIZE; c++)
        {
            if (pos.board[r][c] != EMPTY)
                continue;
            if (!isLegal((Position *)&pos, (short)r, (short)c, myColor))
                continue;

            Position tmp = pos;
            Move m;
            m.color = myColor;
            m.tile[0] = (signed char)r;
            m.tile[1] = (signed char)c;
            doMove(&tmp, &m);

            int diff = (int)tmp.score[(int)myColor] - (int)tmp.score[other];
            int noise = (int)(xorshift64(rng_state) % 10ULL);
            int score = diff * 100 + noise;
            if (!found || score > best_score)
            {
                best_score = score;
                best = m;
                found = 1;
            }
        }
    }

    if (!found)
    {
        best.tile[0] = NULL_MOVE;
        best.tile[1] = 0;
    }
    return best;
}

static py::array_t<int8_t> board_to_numpy(const Position &pos)
{
    py::array_t<int8_t> arr({ARRAY_BOARD_SIZE, ARRAY_BOARD_SIZE});
    auto r = arr.mutable_unchecked<2>();
    for (int i = 0; i < ARRAY_BOARD_SIZE; i++)
    {
        for (int j = 0; j < ARRAY_BOARD_SIZE; j++)
        {
            r(i, j) = static_cast<int8_t>(pos.board[i][j]);
        }
    }
    return arr;
}

static py::array_t<bool> legal_mask_numpy(const Position &pos, char color)
{
    const int n = ARRAY_BOARD_SIZE;
    const int actions = n * n + 1;
    py::array_t<bool> mask({actions});
    auto m = mask.mutable_unchecked<1>();
    for (int a = 0; a < actions; a++)
    {
        m(a) = false;
    }

    int legal_count = 0;
    for (int r = 0; r < n; r++)
    {
        for (int c = 0; c < n; c++)
        {
            if (pos.board[r][c] != EMPTY)
                continue;
            if (isLegal((Position *)&pos, (short)r, (short)c, color))
            {
                m(r * n + c) = true;
                legal_count++;
            }
        }
    }

    if (legal_count == 0)
    {
        m(actions - 1) = true; // NULL_MOVE action
    }

    return mask;
}

static Move action_to_move(int action, char color)
{
    Move m;
    m.color = color;
    if (action == ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE)
    {
        m.tile[0] = NULL_MOVE;
        m.tile[1] = 0;
        return m;
    }
    m.tile[0] = (signed char)(action / ARRAY_BOARD_SIZE);
    m.tile[1] = (signed char)(action % ARRAY_BOARD_SIZE);
    return m;
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    char *ip = (char *)"127.0.0.1";
    char *port_local = (char *)DEFAULT_PORT;
    int mySocket = -1;

    Position gamePosition;
    Move moveReceived;
    Move myMove;
    char myColor = BLACK;

    // RNG for heuristic tie-breaking / epsilon-greedy.
    uint64_t rng_state = 0;
    {
        const char *seed_env = std::getenv("HEXOTHELLO_SAMPLE_SEED");
        if (seed_env && *seed_env)
        {
            rng_state = (uint64_t)strtoull(seed_env, nullptr, 10);
        }
        if (rng_state == 0)
        {
            rng_state = (uint64_t)time(nullptr) ^ (uint64_t)(uintptr_t)&rng_state;
        }
    }

    // ---- Python init ----
    py::scoped_interpreter guard{};
    py::module_ sys = py::module_::import("sys");
    // If launched from a virtualenv (e.g. `poetry run ./cnnClient`), ensure
    // the venv site-packages is on sys.path so we can import torch.
    if (const char *venv = std::getenv("VIRTUAL_ENV"))
    {
        py::object vinfo = sys.attr("version_info");
        int major = vinfo.attr("major").cast<int>();
        int minor = vinfo.attr("minor").cast<int>();
        std::string site = std::string(venv) + "/lib/python" + std::to_string(major) + "." + std::to_string(minor) + "/site-packages";
        sys.attr("path").attr("insert")(0, site);
    }
    // Ensure repo-local python package is importable when launched from repo root.
    sys.attr("path").attr("insert")(0, "cnn_client/python_pkg");

    py::module_ ai = py::module_::import("hexothello_ai.ai_interface");
    py::object select_action_from_c = ai.attr("select_action_from_c");

    // ---- Connect via existing protocol ----
    connectToTarget(port_local, ip, &mySocket);

    while (1)
    {
        int msg = recvMsg(mySocket);
        switch (msg)
        {
        case NM_REQUEST_NAME:
            sendName((char *)"HexCNN", mySocket);
            break;
        case NM_NEW_POSITION:
            getPosition(&gamePosition, mySocket);
            printPosition(&gamePosition);
            break;
        case NM_COLOR_W:
            myColor = WHITE;
            break;
        case NM_COLOR_B:
            myColor = BLACK;
            break;
        case NM_PREPARE_TO_RECEIVE_MOVE:
            getMove(&moveReceived, mySocket);
            moveReceived.color = getOtherSide(myColor);
            doMove(&gamePosition, &moveReceived);
            printPosition(&gamePosition);
            break;
        case NM_REQUEST_MOVE:
        {
            myMove.color = myColor;

            if (!canMove(&gamePosition, myColor))
            {
                myMove.tile[0] = NULL_MOVE;
                myMove.tile[1] = 0;
            }
            else
            {
                // IMPORTANT: the CNN was trained on endgame positions (last N empties).
                // For openings/midgame, a simple heuristic is stronger than using the CNN out-of-distribution.
                const bool hybrid = env_bool("HEXOTHELLO_HYBRID", true);
                const int endgame_empties = env_int("HEXOTHELLO_ENDGAME_EMPTIES", 10);
                const float eps = env_float("HEXOTHELLO_HEURISTIC_EPSILON", 0.0f);
                const bool opening_mcts = env_bool("HEXOTHELLO_OPENING_MCTS", false);

                Move proposed;
                const int empties = count_empty(gamePosition);
                const bool use_heur = hybrid && (empties > endgame_empties);

                if (use_heur && !opening_mcts)
                {
                    // Optional epsilon exploration to break determinism.
                    if (eps > 0.0f && ((double)(xorshift64(&rng_state) % 1000000ULL) / 1000000.0) < (double)eps)
                    {
                        // Pick first legal move (fast) after a random scan start.
                        int start = (int)(xorshift64(&rng_state) % (uint64_t)(ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE));
                        int picked = 0;
                        for (int k = 0; k < ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE && !picked; k++)
                        {
                            int idx = (start + k) % (ARRAY_BOARD_SIZE * ARRAY_BOARD_SIZE);
                            int r = idx / ARRAY_BOARD_SIZE;
                            int c = idx % ARRAY_BOARD_SIZE;
                            if (gamePosition.board[r][c] == EMPTY && isLegal(&gamePosition, (short)r, (short)c, myColor))
                            {
                                proposed.color = myColor;
                                proposed.tile[0] = (signed char)r;
                                proposed.tile[1] = (signed char)c;
                                picked = 1;
                            }
                        }
                        if (!picked)
                        {
                            proposed.tile[0] = NULL_MOVE;
                            proposed.tile[1] = 0;
                            proposed.color = myColor;
                        }
                    }
                    else
                    {
                        proposed = heuristic_move_material(gamePosition, myColor, &rng_state);
                    }
                }
                else
                {
                    // Call Python policy/value with a C-computed legal mask.
                    py::array board = board_to_numpy(gamePosition);
                    py::array legal_mask = legal_mask_numpy(gamePosition, myColor);

                    int action = select_action_from_c(board, (int)gamePosition.turn, (int)myColor, legal_mask, opening_mcts)
                                     .cast<int>();
                    proposed = action_to_move(action, myColor);
                }

                // Authoritative legality enforcement in C.
                // If Python returns an illegal move anyway, fall back to first legal.
                // Also: never send NULL_MOVE if any legal move exists (can happen if
                // the model/bridge returns NULL or if colors desync).
                if (proposed.tile[0] == NULL_MOVE)
                {
                    char c0 = myColor;
                    char c1 = getOtherSide(myColor);
                    int picked = 0;

                    // Prefer our assigned color, but if it can't move and the other can,
                    // pick for the other color (avoids server-side technical loss).
                    if (canMove(&gamePosition, c0))
                    {
                        for (int r = 0; r < ARRAY_BOARD_SIZE && !picked; r++)
                        {
                            for (int c = 0; c < ARRAY_BOARD_SIZE && !picked; c++)
                            {
                                if (isLegal(&gamePosition, (short)r, (short)c, c0))
                                {
                                    proposed.tile[0] = (signed char)r;
                                    proposed.tile[1] = (signed char)c;
                                    proposed.color = c0;
                                    picked = 1;
                                }
                            }
                        }
                    }
                    else if (canMove(&gamePosition, c1))
                    {
                        for (int r = 0; r < ARRAY_BOARD_SIZE && !picked; r++)
                        {
                            for (int c = 0; c < ARRAY_BOARD_SIZE && !picked; c++)
                            {
                                if (isLegal(&gamePosition, (short)r, (short)c, c1))
                                {
                                    proposed.tile[0] = (signed char)r;
                                    proposed.tile[1] = (signed char)c;
                                    proposed.color = c1;
                                    picked = 1;
                                }
                            }
                        }
                    }
                    if (!picked)
                    {
                        proposed.tile[0] = NULL_MOVE;
                        proposed.tile[1] = 0;
                        proposed.color = myColor;
                    }
                }
                else if (!isLegalMove(&gamePosition, &proposed))
                {
                    int picked = 0;
                    for (int r = 0; r < ARRAY_BOARD_SIZE && !picked; r++)
                    {
                        for (int c = 0; c < ARRAY_BOARD_SIZE && !picked; c++)
                        {
                            if (isLegal(&gamePosition, (short)r, (short)c, myColor))
                            {
                                proposed.tile[0] = (signed char)r;
                                proposed.tile[1] = (signed char)c;
                                proposed.color = myColor;
                                picked = 1;
                            }
                        }
                    }
                    if (!picked)
                    {
                        proposed.tile[0] = NULL_MOVE;
                        proposed.tile[1] = 0;
                    }
                }

                myMove = proposed;
            }

            sendMove(&myMove, mySocket);
            doMove(&gamePosition, &myMove);
            printPosition(&gamePosition);
            break;
        }
        case NM_QUIT:
            close(mySocket);
            return 0;
        }
    }

    return 0;
}
