// Standard algebraic notation (SAN, "Nf3", "exd5", "O-O", "e8=Q+") and PGN game text.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "position.h"

namespace rookery {

// The legal moves of a position.
std::vector<Move> legal_moves(const Position& pos);

// A legal move in SAN, with "+" or "#" when it gives check or mate.
std::string move_to_san(Position& pos, Move m);

// One of the position's legal moves written in SAN, or a null move when the text names none (or
// is ambiguous). Accepts the usual variants: check marks and annotations ("!", "?"), "0-0",
// a promotion with or without "=", and a pawn capture without the "x".
Move parse_san(const Position& pos, std::string san);

struct PgnGame {
    std::map<std::string, std::string> tags;
    std::string fen;                 // the starting position (the FEN tag, or the standard one)
    std::vector<std::string> moves;  // main line, in SAN as written
    std::string result;              // "1-0", "0-1", "1/2-1/2" or "*"
};

// The games of a PGN text. Comments ({...} and ;...), variations ((...)), numeric annotation
// glyphs ($1) and move numbers are skipped; only the main line is kept.
std::vector<PgnGame> parse_pgn(const std::string& text);

}  // namespace rookery
