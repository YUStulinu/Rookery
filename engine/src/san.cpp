#include "san.h"

#include <cctype>

#include "movegen.h"

namespace rookery {

std::vector<Move> legal_moves(const Position& pos) {
    MoveList list;
    generate(pos, list);
    std::vector<Move> out;
    for (Move m : list)
        if (pos.legal(m)) out.push_back(m);
    return out;
}

namespace {
const char PIECE_LETTER[] = "PNBRQK";

// The move without check marks: the part that must be unique among the legal moves.
std::string san_body(const Position& pos, Move m) {
    if (m.flags() == KING_CASTLE) return "O-O";
    if (m.flags() == QUEEN_CASTLE) return "O-O-O";
    PieceType t = type_of(pos.piece_on(m.from()));
    std::string s;
    if (t == PAWN) {
        if (m.is_capture()) s += char('a' + file_of(m.from()));
    } else {
        s += PIECE_LETTER[t];
        // Disambiguate by file, then rank, then both, among same-type pieces reaching the square.
        bool same_file = false, same_rank = false, other = false;
        for (Move o : legal_moves(pos)) {
            if (o == m || o.to() != m.to() || o.from() == m.from() || type_of(pos.piece_on(o.from())) != t) continue;
            other = true;
            same_file |= file_of(o.from()) == file_of(m.from());
            same_rank |= rank_of(o.from()) == rank_of(m.from());
        }
        if (other) {
            if (!same_file) s += char('a' + file_of(m.from()));
            else if (!same_rank) s += char('1' + rank_of(m.from()));
            else s += square_name(m.from());
        }
    }
    if (m.is_capture()) s += 'x';
    s += square_name(m.to());
    if (m.is_promotion()) s += std::string("=") + PIECE_LETTER[m.promotion()];
    return s;
}
}  // namespace

std::string move_to_san(Position& pos, Move m) {
    std::string s = san_body(pos, m);
    pos.make(m);
    if (pos.in_check()) s += legal_moves(pos).empty() ? "#" : "+";
    pos.unmake();
    return s;
}

Move parse_san(const Position& pos, std::string san) {
    while (!san.empty() && std::string("+#!?").find(san.back()) != std::string::npos) san.pop_back();
    for (char& c : san)
        if (c == '0') c = 'O';  // "0-0" for "O-O"; no square or piece uses the digit 0
    auto strip = [](std::string s) {
        std::string out;
        for (char c : s)
            if (c != 'x' && c != '=' && c != '-' && c != ':') out += c;
        return out;
    };
    std::string want = strip(san);
    Move found;
    int matches = 0;
    for (Move m : legal_moves(pos)) {
        std::string body = san_body(pos, m);
        std::string got = strip(body);
        // Also accept the fully qualified form ("Ng1f3"), and a pawn capture written "ed5" or "exd5".
        bool ok = got == want || strip(square_name(m.from()) + square_name(m.to())) == want ||
                  (type_of(pos.piece_on(m.from())) != PAWN && !m.is_castle() &&
                   strip(std::string(1, PIECE_LETTER[type_of(pos.piece_on(m.from()))]) + square_name(m.from()) + square_name(m.to())) == want);
        if (ok) {
            found = m;
            ++matches;
        }
    }
    return matches == 1 ? found : Move();
}

std::vector<PgnGame> parse_pgn(const std::string& text) {
    std::vector<PgnGame> games;
    PgnGame g;
    bool in_moves = false;
    auto finish = [&] {
        if (!g.moves.empty() || !g.tags.empty()) {
            g.fen = g.tags.count("FEN") ? g.tags["FEN"] : Position::START_FEN;
            if (g.result.empty()) g.result = g.tags.count("Result") ? g.tags["Result"] : "*";
            games.push_back(g);
        }
        g = PgnGame();
        in_moves = false;
    };
    std::size_t i = 0, n = text.size();
    int depth = 0;  // inside variations
    while (i < n) {
        char c = text[i];
        if (c == '[' && depth == 0) {
            if (in_moves) finish();
            std::size_t end = text.find(']', i);
            if (end == std::string::npos) break;
            std::string tag = text.substr(i + 1, end - i - 1);
            std::size_t sp = tag.find(' '), q1 = tag.find('"'), q2 = tag.rfind('"');
            if (sp != std::string::npos && q1 != std::string::npos && q2 > q1) g.tags[tag.substr(0, sp)] = tag.substr(q1 + 1, q2 - q1 - 1);
            i = end + 1;
        } else if (c == '{') {
            std::size_t end = text.find('}', i);
            i = end == std::string::npos ? n : end + 1;
        } else if (c == ';') {
            std::size_t end = text.find('\n', i);
            i = end == std::string::npos ? n : end + 1;
        } else if (c == '(') {
            ++depth;
            ++i;
        } else if (c == ')') {
            depth = std::max(0, depth - 1);
            ++i;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
        } else {
            std::size_t j = i;
            while (j < n && !std::isspace(static_cast<unsigned char>(text[j])) && std::string("{}();[").find(text[j]) == std::string::npos) ++j;
            std::string tok = text.substr(i, j - i);
            i = j;
            if (depth > 0 || tok[0] == '$') continue;
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") {
                g.result = tok;
                finish();
                continue;
            }
            // Move numbers ("12." or "12..."), possibly glued to the move ("12.e4").
            std::size_t k = 0;
            while (k < tok.size() && std::isdigit(static_cast<unsigned char>(tok[k]))) ++k;
            if (k > 0 && k < tok.size() && tok[k] == '.') {
                while (k < tok.size() && tok[k] == '.') ++k;
                tok = tok.substr(k);
            } else if (k == tok.size()) {
                continue;
            }
            if (tok.empty()) continue;
            in_moves = true;
            g.moves.push_back(tok);
        }
    }
    finish();
    return games;
}

}  // namespace rookery
