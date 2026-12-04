// SPDX-License-Identifier: AGPL-3.0-or-later
// minimice_pgn_stats <games.pgn> [--focus <engine name>]
//
// Reads a fastchess PGN, prints per-engine statistics, the eval-scale comparison between the
// engines, the decisive-ply summary and the terminations. The focus engine defaults to the first
// engine named in the file. Any failure prints "error: ..." and exits with status 1.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "tools/pgnstats/pgn_stats.h"

namespace {

int fail(const std::string& reason) {
    std::cerr << "error: " << reason << '\n';
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    namespace ps = mm::tools::pgnstats;

    std::string path;
    std::string focus;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--focus") {
            if (i + 1 >= argc) return fail("--focus needs an engine name");
            focus = argv[++i];
        } else if (path.empty() && arg.rfind("--", 0) != 0) {
            path = arg;
        } else {
            return fail("usage: minimice_pgn_stats <games.pgn> [--focus <engine name>]");
        }
    }
    if (path.empty()) return fail("usage: minimice_pgn_stats <games.pgn> [--focus <engine name>]");

    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("cannot open " + path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) return fail("read error on " + path);

    auto parsed = ps::parse_pgn(text);
    if (!parsed) return fail(path + ": " + parsed.error());
    const std::vector<ps::GameRecord>& games = parsed.value();
    if (games.empty()) return fail(path + ": no games found");

    if (focus.empty()) {
        focus = games.front().white;
    } else {
        bool found = false;
        for (const auto& g : games) {
            if (g.white == focus || g.black == focus) {
                found = true;
                break;
            }
        }
        if (!found) return fail("focus engine \"" + focus + "\" does not appear in " + path);
    }

    std::size_t misaligned = 0;
    for (const auto& g : games) {
        if (static_cast<int>(g.moves.size()) != g.plies) ++misaligned;
    }
    if (misaligned > 0) {
        std::cerr << "warning: " << misaligned << " of " << games.size()
                  << " games have a different number of parsable move comments than plies; "
                     "they are left out of the eval comparison and decisive-ply analysis\n";
    }

    const ps::Report report = ps::analyse(games, focus);
    std::cout << ps::format_report(report);
    std::cout.flush();
    return 0;
}
