#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

extern "C"
{
#include "board.h"
#include "move.h"
#include "global.h"
}

namespace py = pybind11;

static Position position_from_numpy(py::array_t<int8_t, py::array::c_style | py::array::forcecast> board, int turn)
{
    py::buffer_info info = board.request();
    if (info.ndim != 2)
    {
        throw std::runtime_error("board must be 2D");
    }
    if ((int)info.shape[0] != ARRAY_BOARD_SIZE || (int)info.shape[1] != ARRAY_BOARD_SIZE)
    {
        throw std::runtime_error("board must have shape (ARRAY_BOARD_SIZE, ARRAY_BOARD_SIZE)");
    }

    Position pos;
    pos.turn = (char)turn;
    pos.score[WHITE] = 0;
    pos.score[BLACK] = 0;

    auto *ptr = static_cast<int8_t *>(info.ptr);
    for (int r = 0; r < ARRAY_BOARD_SIZE; r++)
    {
        for (int c = 0; c < ARRAY_BOARD_SIZE; c++)
        {
            int8_t v = ptr[r * ARRAY_BOARD_SIZE + c];
            pos.board[r][c] = (char)v;
            if (v == (int8_t)WHITE)
                pos.score[WHITE] += 1;
            else if (v == (int8_t)BLACK)
                pos.score[BLACK] += 1;
        }
    }
    return pos;
}

static py::array_t<int8_t> board_numpy(const Position &pos)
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

static py::tuple score_tuple(const Position &pos)
{
    return py::make_tuple(pos.score[WHITE], pos.score[BLACK]);
}

static std::vector<std::pair<int, int>> legal_moves(Position pos, char color)
{
    std::vector<std::pair<int, int>> moves;
    for (int r = 0; r < ARRAY_BOARD_SIZE; r++)
    {
        for (int c = 0; c < ARRAY_BOARD_SIZE; c++)
        {
            if (pos.board[r][c] != EMPTY)
            {
                continue;
            }
            if (isLegal(&pos, (short)r, (short)c, color))
            {
                moves.emplace_back(r, c);
            }
        }
    }
    return moves;
}

static bool is_legal_move(Position pos, int r, int c, char color)
{
    return isLegal(&pos, (short)r, (short)c, color) == TRUE;
}

static Position apply_move(Position pos, int r, int c, char color)
{
    Move m;
    m.color = color;
    m.tile[0] = (signed char)r;
    m.tile[1] = (signed char)c;

    // NOTE: legality is still enforced by doMove()/doAllDirections().
    // For safety in Python, callers should check is_legal_move() first.
    doMove(&pos, &m);
    return pos;
}

static Position apply_null_move(Position pos)
{
    Move m;
    m.color = pos.turn;
    m.tile[0] = NULL_MOVE;
    m.tile[1] = 0;
    doMove(&pos, &m);
    return pos;
}

static Position init_position()
{
    Position pos;
    initPosition(&pos);
    return pos;
}

PYBIND11_MODULE(hexothello_rules, m)
{
    m.doc() = "Authoritative HexThello rules bindings (board.c)";

    m.attr("WHITE") = WHITE;
    m.attr("BLACK") = BLACK;
    m.attr("EMPTY") = EMPTY;
    m.attr("ILLEGAL") = ILLEGAL;
    m.attr("OUT_OF_BOUND") = OUT_OF_BOUND;
    m.attr("NULL_MOVE") = NULL_MOVE;
    m.attr("ARRAY_BOARD_SIZE") = ARRAY_BOARD_SIZE;

    py::class_<Position>(m, "Position")
        .def(py::init<>())
        .def_readwrite("turn", &Position::turn)
        .def_property_readonly("score", &score_tuple)
        .def("board_numpy", &board_numpy);

    m.def("board_numpy", &board_numpy, "Export board as int8 numpy array (copy)");
    m.def("score", &score_tuple, "Get (white_score, black_score)");

    m.def("init_position", &init_position);
    m.def("position_from_numpy", &position_from_numpy, "Construct a Position from int8[H,W] board and turn");
    m.def("can_move", [](Position pos, char color)
          { return canMove(&pos, color) == TRUE; });
    m.def("is_legal_move", &is_legal_move);
    m.def("legal_moves", &legal_moves);
    m.def("apply_move", &apply_move);
    m.def("apply_null_move", &apply_null_move);
}
