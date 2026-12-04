// SPDX-License-Identifier: AGPL-3.0-or-later
#include "tools/pgnstats/pgn_stats.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>

namespace mm::tools::pgnstats {

namespace {

constexpr double kMateEvalPawns = 100.0;
constexpr double kRatioMinAbs = 0.3;
constexpr double kRatioMaxAbs = 3.0;
constexpr double kBucketStep = 0.5;
constexpr long kBucketLimit = 6;  // buckets -3.0 .. +3.0 in steps of 0.5
constexpr double kDecisiveEvalPawns = 1.5;
constexpr int kMaxDigitsValue = 1'000'000'000;

[[nodiscard]] bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

[[nodiscard]] std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return s;
}

// Parses an unsigned integer at s[i]; advances i. False when there is no digit or it is too big.
[[nodiscard]] bool parse_uint(std::string_view s, std::size_t& i, int& out) noexcept {
    const std::size_t start = i;
    long long v = 0;
    while (i < s.size() && is_digit(s[i])) {
        v = v * 10 + (s[i] - '0');
        if (v > kMaxDigitsValue) return false;
        ++i;
    }
    if (i == start) return false;
    out = static_cast<int>(v);
    return true;
}

// Parses digits with an optional fraction ("12", "0.36", ".5") at s[i]; advances i.
[[nodiscard]] bool parse_decimal(std::string_view s, std::size_t& i, double& out) noexcept {
    double whole = 0;
    std::size_t int_digits = 0;
    while (i < s.size() && is_digit(s[i])) {
        whole = whole * 10.0 + static_cast<double>(s[i] - '0');
        ++i;
        ++int_digits;
    }
    double frac = 0;
    double div = 1;
    std::size_t frac_digits = 0;
    if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && is_digit(s[i])) {
            frac = frac * 10.0 + static_cast<double>(s[i] - '0');
            div *= 10.0;
            ++i;
            ++frac_digits;
        }
    }
    if (int_digits == 0 && frac_digits == 0) return false;
    out = whole + frac / div;
    return true;
}

[[nodiscard]] double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// ---------------------------------------------------------------------------------------------
// PGN parsing

struct MoveText {
    std::vector<MoveComment> moves;
    int plies = 0;
    std::string last_comment;
    bool has_last_comment = false;
    std::string result_token;
};

[[nodiscard]] bool is_result_token(std::string_view t) noexcept {
    return t == "1-0" || t == "0-1" || t == "1/2-1/2" || t == "*";
}

// Technique: PGN movetext import format (PGN standard, section 8): move-number tokens, brace
// comments, NAGs, variations and the game termination marker.
[[nodiscard]] Result<MoveText> scan_movetext(std::string_view s) {
    MoveText out;
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const char c = s[i];
        if (is_space(c)) {
            ++i;
            continue;
        }
        if (c == '{') {
            const std::size_t end = s.find('}', i + 1);
            if (end == std::string_view::npos) {
                return Result<MoveText>::fail("unterminated '{' comment after half-move " +
                                              std::to_string(out.plies));
            }
            const std::string_view comment = s.substr(i + 1, end - i - 1);
            i = end + 1;
            if (out.plies > 0) {
                out.last_comment.assign(comment.data(), comment.size());
                out.has_last_comment = true;
                if (auto parsed = parse_move_comment(comment)) out.moves.push_back(*parsed);
            }
            continue;
        }
        if (c == ';') {
            const std::size_t end = s.find('\n', i);
            i = (end == std::string_view::npos) ? n : end + 1;
            continue;
        }
        if (c == '(') {
            int depth = 0;
            while (i < n) {
                if (s[i] == '(') ++depth;
                if (s[i] == ')') {
                    --depth;
                    if (depth == 0) {
                        ++i;
                        break;
                    }
                }
                ++i;
            }
            continue;
        }
        const std::size_t start = i;
        while (i < n && !is_space(s[i]) && s[i] != '{' && s[i] != ';' && s[i] != '(') ++i;
        const std::string_view token = s.substr(start, i - start);
        if (token.front() == '$') continue;  // NAG
        if (is_result_token(token)) {
            out.result_token.assign(token.data(), token.size());
            continue;
        }
        std::string_view move = token;
        std::size_t j = 0;
        while (j < token.size() && is_digit(token[j])) ++j;
        if (j > 0 && j < token.size() && token[j] == '.') {
            while (j < token.size() && token[j] == '.') ++j;
            move = token.substr(j);
        }
        if (move.empty()) continue;  // bare move number
        ++out.plies;
    }
    return Result<MoveText>::ok(std::move(out));
}

struct PendingGame {
    bool has_tags = false;
    bool in_moves = false;
    std::string white, black, result, termination_tag;
    bool has_plycount = false;
    int plycount = 0;
    std::size_t mt_begin = 0;
    std::size_t mt_end = 0;
    int first_line = 0;
};

[[nodiscard]] Result<void> finish_game(std::string_view text, const PendingGame& g,
                                       std::vector<GameRecord>& out) {
    const std::string where = "game " + std::to_string(out.size() + 1) + " (line " +
                              std::to_string(g.first_line) + ")";
    if (g.white.empty() || g.black.empty()) {
        return Result<void>::fail(where + ": missing White or Black tag");
    }
    MoveText mt;
    if (g.in_moves) {
        auto scanned = scan_movetext(text.substr(g.mt_begin, g.mt_end - g.mt_begin));
        if (!scanned) return Result<void>::fail(where + ": " + scanned.error());
        mt = std::move(scanned).value();
    }
    GameRecord rec;
    rec.white = g.white;
    rec.black = g.black;
    rec.result = g.result.empty() ? mt.result_token : g.result;
    rec.plies = g.has_plycount ? g.plycount : mt.plies;
    rec.moves = std::move(mt.moves);
    if (mt.has_last_comment) {
        const std::size_t sep = mt.last_comment.rfind(", ");
        if (sep != std::string::npos) {
            const std::string_view rest =
                trim(std::string_view(mt.last_comment).substr(sep + 2));
            rec.termination.assign(rest.data(), rest.size());
        }
    }
    if (rec.termination.empty()) rec.termination = g.termination_tag;
    out.push_back(std::move(rec));
    return Result<void>::ok();
}

}  // namespace

std::optional<MoveComment> parse_move_comment(std::string_view text) {
    std::string_view body = trim(text);
    const std::size_t comma = body.find(',');
    if (comma != std::string_view::npos) body = trim(body.substr(0, comma));

    MoveComment mc;
    if (body == "book") {
        mc.book = true;
        return mc;
    }

    std::size_t i = 0;
    int sign = 1;
    if (i < body.size() && (body[i] == '+' || body[i] == '-')) {
        sign = (body[i] == '-') ? -1 : 1;
        ++i;
    }
    if (i < body.size() && body[i] == 'M') {
        ++i;
        int plies_to_mate = 0;
        if (!parse_uint(body, i, plies_to_mate)) return std::nullopt;
        mc.mate = true;
        mc.mate_in = sign * plies_to_mate;
        mc.eval_pawns = static_cast<double>(sign) * kMateEvalPawns;
    } else {
        double value = 0;
        if (!parse_decimal(body, i, value)) return std::nullopt;
        mc.eval_pawns = static_cast<double>(sign) * value;
    }
    mc.has_eval = true;

    if (i >= body.size() || body[i] != '/') return std::nullopt;
    ++i;
    if (!parse_uint(body, i, mc.depth)) return std::nullopt;
    while (i < body.size() && is_space(body[i])) ++i;
    if (!parse_decimal(body, i, mc.seconds)) return std::nullopt;
    if (i >= body.size() || body[i] != 's') return std::nullopt;
    ++i;
    if (!trim(body.substr(i)).empty()) return std::nullopt;
    return mc;
}

Result<std::vector<GameRecord>> parse_pgn(std::string_view text) {
    std::vector<GameRecord> games;
    PendingGame cur;
    std::size_t pos = 0;
    int line_no = 0;
    while (pos < text.size()) {
        const std::size_t nl = text.find('\n', pos);
        const std::size_t line_end = (nl == std::string_view::npos) ? text.size() : nl;
        const std::size_t next = (nl == std::string_view::npos) ? text.size() : nl + 1;
        ++line_no;
        const std::string_view t = trim(text.substr(pos, line_end - pos));
        if (!t.empty()) {
            if (t.front() == '[') {
                if (cur.in_moves || (cur.has_tags && t.substr(0, 7) == "[Event ")) {
                    if (auto r = finish_game(text, cur, games); !r) {
                        return Result<std::vector<GameRecord>>::fail(r.error());
                    }
                    cur = PendingGame{};
                }
                const std::size_t q1 = t.find('"');
                const std::size_t q2 = t.rfind('"');
                if (q1 == std::string_view::npos || q2 <= q1 || t.back() != ']') {
                    return Result<std::vector<GameRecord>>::fail("line " +
                                                                 std::to_string(line_no) +
                                                                 ": malformed tag pair");
                }
                const std::string_view name = trim(t.substr(1, q1 - 1));
                const std::string_view value = t.substr(q1 + 1, q2 - q1 - 1);
                if (name.empty()) {
                    return Result<std::vector<GameRecord>>::fail("line " +
                                                                 std::to_string(line_no) +
                                                                 ": tag pair without a name");
                }
                if (!cur.has_tags) cur.first_line = line_no;
                cur.has_tags = true;
                if (name == "White") {
                    cur.white.assign(value.data(), value.size());
                } else if (name == "Black") {
                    cur.black.assign(value.data(), value.size());
                } else if (name == "Result") {
                    cur.result.assign(value.data(), value.size());
                } else if (name == "Termination") {
                    cur.termination_tag.assign(value.data(), value.size());
                } else if (name == "PlyCount") {
                    std::size_t k = 0;
                    int ply_count = 0;
                    if (!parse_uint(value, k, ply_count) || k != value.size()) {
                        return Result<std::vector<GameRecord>>::fail(
                            "line " + std::to_string(line_no) + ": PlyCount is not an integer");
                    }
                    cur.has_plycount = true;
                    cur.plycount = ply_count;
                }
            } else {
                if (!cur.in_moves) {
                    cur.in_moves = true;
                    cur.mt_begin = pos;
                    if (!cur.has_tags) cur.first_line = line_no;
                }
                cur.mt_end = line_end;
            }
        }
        pos = next;
    }
    if (cur.has_tags || cur.in_moves) {
        if (auto r = finish_game(text, cur, games); !r) {
            return Result<std::vector<GameRecord>>::fail(r.error());
        }
    }
    return Result<std::vector<GameRecord>>::ok(std::move(games));
}

// ---------------------------------------------------------------------------------------------
// Analysis

namespace {

enum class Outcome { kWhiteWin, kBlackWin, kDraw, kNone };

[[nodiscard]] Outcome outcome_of(const std::string& result) noexcept {
    if (result == "1-0") return Outcome::kWhiteWin;
    if (result == "0-1") return Outcome::kBlackWin;
    if (result == "1/2-1/2") return Outcome::kDraw;
    return Outcome::kNone;
}

struct EngineAcc {
    EngineStats stats;
    double depth_sum = 0;
    std::uint64_t depth_moves = 0;  // non-book, non-mate moves (a mate comment's depth is not a search depth)
    double seconds_sum = 0;
    std::uint64_t games = 0;
};

[[nodiscard]] EngineAcc& acc_for(std::vector<EngineAcc>& all, const std::string& name) {
    for (auto& a : all) {
        if (a.stats.name == name) return a;
    }
    all.emplace_back();
    all.back().stats.name = name;
    return all.back();
}

}  // namespace

Report analyse(const std::vector<GameRecord>& games, std::string_view focus_engine) {
    Report report;
    report.games = static_cast<int>(games.size());

    std::vector<EngineAcc> accs;
    double plies_sum = 0;
    std::map<std::string, int> term_counts;

    for (const auto& g : games) {
        plies_sum += static_cast<double>(g.plies);
        ++term_counts[g.termination.empty() ? std::string("unknown") : g.termination];
        const Outcome outcome = outcome_of(g.result);
        const std::string* const names[2] = {&g.white, &g.black};
        for (std::size_t side = 0; side < 2; ++side) {
            EngineAcc& a = acc_for(accs, *names[side]);
            ++a.games;
            for (std::size_t i = side; i < g.moves.size(); i += 2) {
                const MoveComment& m = g.moves[i];
                if (m.book) continue;
                ++a.stats.moves;
                if (!m.mate) {
                    a.depth_sum += static_cast<double>(m.depth);
                    ++a.depth_moves;
                }
                a.seconds_sum += m.seconds;
            }
            const bool won = (side == 0 && outcome == Outcome::kWhiteWin) ||
                             (side == 1 && outcome == Outcome::kBlackWin);
            const bool lost = (side == 0 && outcome == Outcome::kBlackWin) ||
                              (side == 1 && outcome == Outcome::kWhiteWin);
            if (won) {
                ++a.stats.wins;
            } else if (lost) {
                ++a.stats.losses;
            } else if (outcome == Outcome::kDraw) {
                ++a.stats.draws;
            }
        }
    }
    report.mean_plies = games.empty() ? 0.0 : plies_sum / static_cast<double>(games.size());

    for (auto& a : accs) {
        if (a.depth_moves > 0) a.stats.mean_depth = a.depth_sum / static_cast<double>(a.depth_moves);
        if (a.stats.moves > 0) {
            a.stats.mean_seconds = a.seconds_sum / static_cast<double>(a.stats.moves);
        }
        if (a.games > 0) a.stats.mean_clock_per_game = a.seconds_sum / static_cast<double>(a.games);
        report.engines.push_back(a.stats);
    }

    report.focus.assign(focus_engine.data(), focus_engine.size());
    if (report.focus.empty() && !report.engines.empty()) report.focus = report.engines.front().name;

    // Eval comparison and decisive ply.
    std::vector<double> ratios;
    std::map<long, std::vector<double>> buckets;
    std::vector<double> decisive_plies;
    std::vector<double> decisive_focus_evals;

    for (const auto& g : games) {
        if (static_cast<int>(g.moves.size()) != g.plies) continue;
        std::size_t parity = 0;
        if (g.white == report.focus) {
            parity = 0;
        } else if (g.black == report.focus) {
            parity = 1;
        } else {
            continue;
        }
        const std::size_t n = g.moves.size();

        for (std::size_t i = parity; i + 1 < n; i += 2) {
            const MoveComment& fm = g.moves[i];
            const MoveComment& om = g.moves[i + 1];
            if (fm.book || om.book || !fm.has_eval || !om.has_eval || fm.mate || om.mate) continue;
            const double v_focus = fm.eval_pawns;
            const double v_other = -om.eval_pawns;
            const double abs_other = std::fabs(v_other);
            if (abs_other >= kRatioMinAbs && abs_other <= kRatioMaxAbs && v_focus * v_other > 0) {
                ratios.push_back(v_focus / v_other);
            }
            const long key = std::lround(v_other / kBucketStep);
            if (key >= -kBucketLimit && key <= kBucketLimit) buckets[key].push_back(v_focus);
        }

        const Outcome outcome = outcome_of(g.result);
        const bool focus_won = (parity == 0 && outcome == Outcome::kWhiteWin) ||
                               (parity == 1 && outcome == Outcome::kBlackWin);
        if (focus_won) continue;
        for (std::size_t j = 1 - parity; j < n; j += 2) {
            const MoveComment& om = g.moves[j];
            if (om.book || !om.has_eval || om.eval_pawns < kDecisiveEvalPawns) continue;
            ++report.decisive_games;
            decisive_plies.push_back(static_cast<double>(j + 1));
            for (std::size_t k = j; k-- > 0;) {
                if (k % 2 != parity) continue;
                const MoveComment& fm = g.moves[k];
                if (fm.book || !fm.has_eval) continue;
                decisive_focus_evals.push_back(fm.eval_pawns);
                break;
            }
            break;
        }
    }

    report.eval_ratio_median = median(ratios);
    report.eval_ratio_samples = ratios.size();
    for (const auto& [key, values] : buckets) {
        report.eval_buckets.emplace_back(static_cast<double>(key) * kBucketStep, median(values));
    }
    report.decisive_ply_median = median(decisive_plies);
    report.focus_eval_at_decisive_median = median(decisive_focus_evals);

    report.terminations.assign(term_counts.begin(), term_counts.end());
    std::sort(report.terminations.begin(), report.terminations.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });
    return report;
}

std::string format_report(const Report& report) {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    os << "games: " << report.games << '\n';
    os << "mean_plies: " << report.mean_plies << '\n';
    for (const auto& e : report.engines) {
        os << "engine " << e.name << ": games=" << (e.wins + e.losses + e.draws)
           << " wins=" << e.wins << " losses=" << e.losses << " draws=" << e.draws
           << " moves=" << e.moves << " mean_depth=" << e.mean_depth
           << " mean_seconds_per_move=";
        os.precision(3);
        os << e.mean_seconds;
        os.precision(2);
        os << " mean_clock_seconds_per_game=" << e.mean_clock_per_game << '\n';
    }
    os << "focus: " << report.focus << '\n';
    os << "eval_ratio_median: " << report.eval_ratio_median
       << " (focus eval / other eval, samples=" << report.eval_ratio_samples << ")\n";
    for (const auto& [other, focus_median] : report.eval_buckets) {
        os << "eval_bucket other=" << other << " focus_median=" << focus_median << '\n';
    }
    os << "decisive_games: " << report.decisive_games << '\n';
    os << "decisive_ply_median: " << report.decisive_ply_median << '\n';
    os << "focus_eval_at_decisive_median: " << report.focus_eval_at_decisive_median << '\n';
    for (const auto& [name, count] : report.terminations) {
        os << "termination " << name << ": " << count << '\n';
    }
    return os.str();
}

}  // namespace mm::tools::pgnstats
