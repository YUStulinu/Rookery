// rookery-review: Rookery's analysis on the command line, for an AI agent (or anyone) that cannot
// calculate chess itself. Every answer is JSON on standard output.
//
//   rookery-review review GAME.pgn [--game N] [--nodes N]
//       every move of a game: the engine's evaluation, its best move and line, and how much
//       winning chance the move played gave away; each side's accuracy; the key moments
//   rookery-review games (--lichess USER | --chesscom USER) [--max 10] [--out games.pgn]
//       the user's latest games, downloaded from the public Lichess or chess.com API (with curl,
//       which Windows, macOS and Linux include) into a PGN file, listed newest first
//   rookery-review analyse --fen FEN [--line "SAN moves"] [--nodes N]
//       a position: the best move, the line, the evaluation; with --line, whether each move of the
//       line is legal and what the position is worth at its end
//
// The search is limited by nodes, not time (default 400000, about a third of a second), so the
// same input always gives the same answer on any computer. Scores are from White's point of view.
// Moves are graded the way Lichess grades them, by the loss in winning chance (win% from the
// centipawn score): inaccuracy from 5 points, mistake from 10, blunder from 15. In a position
// already won or lost the winning chance barely moves, so each move also reports the centipawns
// it gave away (scores capped at +-10 pawns).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "nnue.h"
#include "san.h"
#include "search.h"

using namespace rookery;

namespace {

std::string json_str(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out += '\\', out += char(c);
        else if (c < 0x20) out += ' ';
        else out += char(c);
    }
    return out + "\"";
}

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "error: " << msg << "\n";
    std::exit(1);
}

struct Eval {
    int cp = 0;    // White's view; a mate is +-10000 here
    int mate = 0;  // moves to mate, White's view (positive: White mates); 0 when none
    bool game_over = false;
    std::string over;  // "checkmate" or "draw" when game_over
    std::string best_san;
    std::vector<std::string> line;  // SAN
};

// Lichess's winning chance for White, 0-100, from a centipawn score.
double win_pct(int cp) {
    cp = std::clamp(cp, -1000, 1000);
    return 50 + 50 * (2 / (1 + std::exp(-0.00368208 * cp)) - 1);
}

// The grade and note of a move that is not the engine's first choice, by Lichess's own rule
// (lila, modules/tree/src/main/Advice.scala). dir: 1 for White, -1 for Black.
std::pair<std::string, std::string> judge(const Eval& before, const Eval& after, int dir) {
    auto step = [](double x, double blunder, double mistake, double inaccuracy) {
        return std::string(x >= blunder ? "blunder" : x >= mistake ? "mistake" : x >= inaccuracy ? "inaccuracy" : "good");
    };
    int mb = dir * before.mate, ma = dir * after.mate;
    if (after.over == "checkmate" || (mb && ma && (mb > 0) == (ma > 0)) || mb < 0) return {"good", ""};
    if (ma < 0)  // the closer to lost before it, the less the move changed
        return {mb ? "blunder" : step(dir * before.cp, -700, -999, -INFINITY), "allows a forced mate"};
    if (mb) return {step(-dir * after.cp, -700, -999, -INFINITY), "misses a forced mate"};
    if (ma) return {"good", ""};
    auto chance = [&](const Eval& e) { return 100 / (1 + std::exp(-0.00368208 * dir * e.cp)); };  // win_pct() stops at 10 pawns, this does not
    return {step(chance(before) - chance(after), 15, 10, 5), ""};
}

std::string eval_json(const Eval& e) {
    std::ostringstream o;
    if (e.game_over) o << "{\"game_over\": \"" << e.over << "\"}";
    else if (e.mate) o << "{\"mate\": " << e.mate << "}";
    else o << "{\"cp\": " << e.cp << "}";
    return o.str();
}

class Analyser {
public:
    Analyser(const std::string& net_path, std::uint64_t nodes) : tt_(64), search_(tt_), nodes_(nodes) {
        std::string error;
        auto net = nnue::load(net_path, &error);
        if (!net) fail("the network file " + net_path + " could not be loaded (" + error + ")");
        search_.set_network(net);
    }

    void new_game() {
        tt_.clear();
        search_.clear();
    }

    Eval evaluate(Position& pos) {
        Eval e;
        Color stm = pos.side_to_move();
        int sign = stm == WHITE ? 1 : -1;
        if (legal_moves(pos).empty()) {
            e.game_over = true;
            e.over = pos.in_check() ? "checkmate" : "draw";  // stalemate is a draw
            if (pos.in_check()) e.cp = -sign * 10000;           // the side to move lost
            return e;
        }
        if (pos.is_draw(0)) {
            e.game_over = true;  // repetition, fifty moves or insufficient material
            e.over = "draw";
            return e;
        }
        Limits limits;
        limits.nodes = nodes_;
        std::string pv;
        Value score = 0;
        Move best = search_.think(pos, limits, [&](const SearchInfo& i) {
            pv = i.pv;
            score = i.score;
        });
        if (std::abs(score) >= VALUE_MATE_IN_MAX) {
            int moves = score > 0 ? (VALUE_MATE - score + 1) / 2 : -(VALUE_MATE + score) / 2;
            e.mate = sign * moves;
            e.cp = sign * (score > 0 ? 10000 : -10000);
        } else {
            e.cp = sign * score;
        }
        e.best_san = move_to_san(pos, best);
        // The line in SAN, replayed on the position (at most 8 plies).
        std::istringstream in(pv);
        std::string uci;
        int made = 0;
        while (in >> uci && made < 8) {
            Move m = pos.parse_uci(uci);
            if (m.is_null()) break;
            e.line.push_back(move_to_san(pos, m));
            pos.make(m);
            ++made;
        }
        while (made--) pos.unmake();
        return e;
    }

private:
    TranspositionTable tt_;
    Search search_;
    std::uint64_t nodes_;
};

std::string line_json(const std::vector<std::string>& line) {
    std::string s = "[";
    for (std::size_t i = 0; i < line.size(); ++i) s += (i ? ", " : "") + json_str(line[i]);
    return s + "]";
}

std::string arg(const std::vector<std::string>& a, const std::string& key, const std::string& def = "") {
    for (std::size_t i = 0; i + 1 < a.size(); ++i)
        if (a[i] == key) return a[i + 1];
    return def;
}

int review(Analyser& an, const std::string& path, int game_no, long long nodes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open " + path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto games = parse_pgn(text);
    if (games.empty()) fail("no game found in " + path);
    if (game_no < 1 || game_no > int(games.size())) fail("--game must be between 1 and " + std::to_string(games.size()));
    const PgnGame& g = games[game_no - 1];
    Position pos;
    if (!pos.set_fen(g.fen)) fail("the game's FEN tag cannot be read: " + g.fen);

    // Check the whole game first: an agent must not be told about moves that were never legal.
    {
        Position p = pos;
        for (std::size_t i = 0; i < g.moves.size(); ++i) {
            Move m = parse_san(p, g.moves[i]);
            if (m.is_null()) {
                int number = p.fullmove();
                fail("move " + std::to_string(number) + (p.side_to_move() == WHITE ? ". " : "... ") + g.moves[i] +
                     " is not a legal move in that position (or is ambiguous)");
            }
            p.make(m);
        }
    }

    an.new_game();
    std::vector<Eval> evals;
    std::vector<std::string> sans;
    std::vector<int> numbers;
    std::vector<Color> movers;
    evals.push_back(an.evaluate(pos));
    for (const std::string& s : g.moves) {
        Move m = parse_san(pos, s);
        numbers.push_back(pos.fullmove());
        movers.push_back(pos.side_to_move());
        sans.push_back(move_to_san(pos, m));
        pos.make(m);
        evals.push_back(an.evaluate(pos));
    }

    struct Graded {
        double loss;
        std::string grade;
    };
    std::vector<Graded> grades;
    double acc_sum[2] = {0, 0};
    int acc_n[2] = {0, 0};
    int counts[2][3] = {};  // inaccuracies, mistakes, blunders
    std::ostringstream moves;
    for (std::size_t i = 0; i < sans.size(); ++i) {
        const Eval& before = evals[i];
        const Eval& after = evals[i + 1];
        Color c = movers[i];
        double wb = win_pct(before.cp), wa = win_pct(after.cp);
        if (c == BLACK) wb = 100 - wb, wa = 100 - wa;
        double loss = std::max(0.0, wb - wa);
        int cp_lost = std::max(0, (c == WHITE ? 1 : -1) * (std::clamp(before.cp, -1000, 1000) - std::clamp(after.cp, -1000, 1000)));
        bool best = sans[i] == before.best_san;
        if (best) loss = 0, cp_lost = 0;  // the engine's own choice; any difference is search noise
        auto [grade, note] = best ? std::pair<std::string, std::string>{"best", ""} : judge(before, after, c == WHITE ? 1 : -1);
        if (grade == "inaccuracy") ++counts[c][0];
        if (grade == "mistake") ++counts[c][1];
        if (grade == "blunder") ++counts[c][2];
        double acc = std::clamp(103.1668 * std::exp(-0.04354 * loss) - 3.1669, 0.0, 100.0);
        acc_sum[c] += acc;
        ++acc_n[c];
        grades.push_back({loss, grade});
        moves << (i ? ",\n  " : "\n  ") << "{\"ply\": " << i + 1 << ", \"move_number\": " << numbers[i] << ", \"side\": \""
              << (c == WHITE ? "white" : "black") << "\", \"move\": " << json_str(sans[i]) << ", \"grade\": \"" << grade << "\""
              << (note.empty() ? std::string() : ", \"note\": " + json_str(note)) << ", \"win_chance_lost\": " << std::round(loss * 10) / 10 << ", \"cp_lost\": " << cp_lost << ", \"eval_before\": " << eval_json(before)
              << ", \"best_move\": " << json_str(before.best_san) << ", \"best_line\": " << line_json(before.line)
              << ", \"eval_after\": " << eval_json(after) << "}";
    }

    // Key moments: the costliest mistakes and blunders, worst first.
    std::vector<std::size_t> key;
    for (std::size_t i = 0; i < grades.size(); ++i)
        if (grades[i].grade == "mistake" || grades[i].grade == "blunder") key.push_back(i);
    std::stable_sort(key.begin(), key.end(), [&](auto a, auto b) { return grades[a].loss > grades[b].loss; });
    if (key.size() > 6) key.resize(6);
    std::sort(key.begin(), key.end());

    auto tag = [&](const std::string& k) { return g.tags.count(k) ? g.tags.at(k) : std::string(); };
    const Eval& last = evals.back();
    std::ostringstream o;
    o << "{\n \"game\": {\"white\": " << json_str(tag("White")) << ", \"black\": " << json_str(tag("Black")) << ", \"event\": "
      << json_str(tag("Event")) << ", \"date\": " << json_str(tag("Date")) << ", \"result\": " << json_str(g.result)
      << ", \"plies\": " << sans.size() << ", \"games_in_file\": " << games.size() << "},\n";
    o << " \"engine\": {\"name\": \"Rookery\", \"nodes_per_position\": " << nodes << "},\n";
    for (int c = 0; c < 2; ++c) {
        o << " \"" << (c == WHITE ? "white" : "black") << "\": {\"accuracy\": "
          << (acc_n[c] ? std::round(acc_sum[c] / acc_n[c] * 10) / 10 : 0.0) << ", \"inaccuracies\": " << counts[c][0]
          << ", \"mistakes\": " << counts[c][1] << ", \"blunders\": " << counts[c][2] << "},\n";
    }
    o << " \"final_eval\": " << eval_json(last) << ",\n";
    o << " \"key_moments\": [";
    for (std::size_t k = 0; k < key.size(); ++k) o << (k ? ", " : "") << key[k] + 1;
    o << "],\n \"moves\": [" << moves.str() << "\n ]\n}\n";
    std::string out = o.str();
    std::cout << out;
    return 0;
}

int analyse(Analyser& an, const std::string& fen, const std::string& line) {
    Position pos;
    if (!pos.set_fen(fen)) fail("the FEN cannot be read: " + fen);
    an.new_game();
    std::ostringstream o;
    Eval e = an.evaluate(pos);
    o << "{\n \"fen\": " << json_str(pos.fen()) << ",\n \"side_to_move\": \"" << (pos.side_to_move() == WHITE ? "white" : "black")
      << "\",\n \"legal_moves\": " << legal_moves(pos).size() << ",\n \"eval\": "
      << eval_json(e) << ",\n \"best_move\": " << json_str(e.best_san)
      << ",\n \"best_line\": " << line_json(e.line);
    if (!line.empty()) {
        std::istringstream in(line);
        std::string tok;
        std::vector<std::string> played;
        std::string illegal;
        int made = 0;
        while (in >> tok) {
            std::size_t k = 0;
            while (k < tok.size() && (std::isdigit(static_cast<unsigned char>(tok[k])) || tok[k] == '.')) ++k;
            if (k == tok.size()) continue;  // a move number
            tok = tok.substr(k);
            Move m = parse_san(pos, tok);
            if (m.is_null()) {
                illegal = tok;
                break;
            }
            played.push_back(move_to_san(pos, m));
            pos.make(m);
            ++made;
        }
        o << ",\n \"line\": {\"moves\": " << line_json(played) << ", \"legal\": " << (illegal.empty() ? "true" : "false");
        if (!illegal.empty()) o << ", \"first_illegal\": " << json_str(illegal) << ", \"after\": " << made << " moves";
        Eval end = an.evaluate(pos);
        o << ", \"fen_at_end\": " << json_str(pos.fen()) << ", \"eval_at_end\": "
          << eval_json(end) << ", \"best_reply\": " << json_str(end.best_san)
          << "}";
    }
    o << "\n}\n";
    std::cout << o.str();
    return 0;
}

// ---- the user's games from Lichess or chess.com ----------------------------------------------------

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

bool valid_user(const std::string& u) {
    if (u.size() < 2 || u.size() > 50) return false;
    for (unsigned char c : u)
        if (!std::isalnum(c) && c != '_' && c != '-') return false;
    return true;
}

// The body of an HTTPS GET, through the system's curl (no TLS library in the engine). Only URLs
// built here from a checked user name are fetched.
std::string http_get(const std::string& url) {
    std::string cmd = "curl -sfL --max-time 90 -A rookery-review -H \"Accept: application/x-chess-pgn\" \"" + url + "\"";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) fail("could not run curl: it is needed to download games");
    std::string out;
    char buf[65536];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
    if (pclose(p) != 0) fail("the download failed (is the user name right, and is the computer online?): " + url);
    return out;
}

// The games of a PGN text, each from its first tag to the next game's.
std::vector<std::string> split_games(const std::string& text) {
    std::vector<std::string> out;
    std::size_t start = text.find("[Event ");
    while (start != std::string::npos) {
        std::size_t next = text.find("\n[Event ", start + 1);
        std::string g = text.substr(start, next == std::string::npos ? std::string::npos : next + 1 - start);
        while (!g.empty() && (g.back() == '\n' || g.back() == '\r' || g.back() == ' ')) g.pop_back();
        out.push_back(g);
        start = next == std::string::npos ? next : next + 1;
    }
    return out;
}

std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int games(const std::string& lichess, const std::string& chesscom, int max, const std::string& out_path) {
    if (lichess.empty() == chesscom.empty()) fail("give one of --lichess USER or --chesscom USER");
    std::string user = lichess.empty() ? chesscom : lichess;
    if (!valid_user(user)) fail("a user name is letters, digits, '_' and '-'");
    if (max < 1 || max > 50) fail("--max must be between 1 and 50");
    std::vector<std::string> list;  // newest first
    if (!lichess.empty()) {
        list = split_games(http_get("https://lichess.org/api/games/user/" + user + "?max=" + std::to_string(max) +
                                    "&moves=true&tags=true&clocks=false&evals=false&opening=true"));
    } else {
        // Monthly archives, oldest first; the latest months hold the latest games.
        std::string idx = http_get("https://api.chess.com/pub/player/" + lower(user) + "/games/archives");
        std::vector<std::string> archives;
        for (std::size_t at = idx.find("https://"); at != std::string::npos; at = idx.find("https://", at + 1))
            archives.push_back(idx.substr(at, idx.find('"', at) - at));
        int months = 0;
        for (auto it = archives.rbegin(); it != archives.rend() && int(list.size()) < max && months < 3; ++it, ++months) {
            auto month = split_games(http_get(*it + "/pgn"));
            for (auto g = month.rbegin(); g != month.rend() && int(list.size()) < max; ++g) list.push_back(*g);
        }
    }
    if (list.empty()) fail("no games found for " + user);
    std::ofstream f(out_path, std::ios::binary);
    if (!f) fail("cannot write " + out_path);
    std::ostringstream o;
    o << "{\n \"file\": " << json_str(out_path) << ",\n \"user\": " << json_str(user) << ",\n \"site\": \""
      << (lichess.empty() ? "chess.com" : "lichess") << "\",\n \"games\": [";
    for (std::size_t i = 0; i < list.size(); ++i) {
        f << list[i] << "\n\n";
        auto parsed = parse_pgn(list[i]);
        if (parsed.empty()) continue;
        auto& t = parsed[0].tags;
        auto tag = [&](const char* k) { return t.count(k) ? t.at(k) : std::string(); };
        std::string color = lower(tag("White")) == lower(user) ? "white" : lower(tag("Black")) == lower(user) ? "black" : "";
        std::string url = tag("Link").empty() ? tag("Site") : tag("Link");
        o << (i ? "," : "") << "\n  {\"game\": " << i + 1 << ", \"date\": " << json_str(tag("Date")) << ", \"white\": "
          << json_str(tag("White")) << ", \"black\": " << json_str(tag("Black")) << ", \"result\": " << json_str(parsed[0].result)
          << ", \"user_played\": " << json_str(color) << ", \"white_elo\": " << json_str(tag("WhiteElo")) << ", \"black_elo\": "
          << json_str(tag("BlackElo")) << ", \"time_control\": " << json_str(tag("TimeControl")) << ", \"opening\": "
          << json_str(tag("Opening").empty() ? tag("ECO") : tag("Opening")) << ", \"moves\": " << (parsed[0].moves.size() + 1) / 2
          << ", \"url\": " << json_str(url) << "}";
    }
    o << "\n ]\n}\n";
    std::cout << o.str();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> a(argv + 1, argv + argc);
    if (a.empty())
        fail("usage: rookery-review review GAME.pgn [--game N] [--nodes N] | games (--lichess USER | --chesscom USER) [--max 10] | analyse --fen FEN [--line \"...\"] [--nodes N]");
    if (a[0] == "games")
        return games(arg(a, "--lichess"), arg(a, "--chesscom"), std::atoi(arg(a, "--max", "10").c_str()), arg(a, "--out", "games.pgn"));
    std::string dir = std::filesystem::absolute(argv[0]).parent_path().string();
    std::string net = arg(a, "--net", (std::filesystem::path(dir) / "rookery.nnue").string());
    long long nodes = std::atoll(arg(a, "--nodes", "400000").c_str());
    if (nodes < 1000 || nodes > 100000000) fail("--nodes must be between 1000 and 100000000");
    Analyser an(net, std::uint64_t(nodes));
    if (a[0] == "review") {
        if (a.size() < 2 || a[1].rfind("--", 0) == 0) fail("usage: rookery-review review GAME.pgn [--game N] [--nodes N]");
        return review(an, a[1], std::atoi(arg(a, "--game", "1").c_str()), nodes);
    }
    if (a[0] == "analyse" || a[0] == "analyze") {
        std::string fen = arg(a, "--fen", Position::START_FEN);
        return analyse(an, fen, arg(a, "--line"));
    }
    fail("unknown command " + a[0]);
}
