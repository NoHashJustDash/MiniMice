// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "board/position.h"
#include "nnue/evaluator.h"
#include "platform/cpu_features.h"
#include "search/search.h"
#include "search/threads.h"
#include "search/tt.h"

namespace mm::cli {

// Full UCI command loop.
//
// Commands: uci, debug on|off (accepted, no effect), isready, ucinewgame, setoption, position,
// go, stop, ponderhit, bench [depth], eval, perft <depth>, quit. `stop` returns once the
// bestmove line has been printed. Every malformed or unsupported input fails loudly: the line
// "info string CRITICAL ERROR <command>: <reason>" is printed and execute() returns
// Status::Failed (the caller exits).
//
// Construction: calls search::initialize(), sizes the TT to the default Hash, creates the
// pool with one thread. A failure there throws std::runtime_error (it cannot be reported
// through Status because no command is running yet).
//
// Asynchronous search: `go` returns immediately (Status::Continue) after starting the
// ThreadPool; the command thread keeps reading input so `stop`, `ponderhit`, `isready` and
// `quit` work during a search. The search's info and bestmove lines are printed from the search
// threads. All output (from the command thread and the search threads) is serialised by
// out_mutex_, one whole line (or block) at a time, through emit().
//
// While a search is running ONLY uci, debug, isready, stop, ponderhit and quit are accepted; every
// other command fails loudly with the reason "search in progress". A search is considered
// finished once its bestmove line has been printed (the pool is idle by then).
//
// Defaults and ranges of the options (setoption name <Name> value <v>; names case-insensitive;
// a name may contain spaces, e.g. "Move Overhead", up to the "value" token):
//   Hash            spin  16     kMinHashMb..kMaxHashMb   resizes and clears the TT
//   Threads         spin  1      1..kMaxThreads
//   Move Overhead   spin  30     0..5000 (ms)
//   MultiPV         spin  1      1..kMaxMultiPv
//   Ponder          check false  (accepted; pondering is driven by `go ponder`)
//   UCI_Chess960    check false  (existing behaviour, unchanged)
//   Clear Hash      button       (no "value"); clears the TT
//   Large Pages     check false  takes effect immediately by resizing the TT; a failure (large
//                                pages required but unavailable) is a CRITICAL ERROR
//   EvalFile        string       loads a network file; "<empty>" (or an empty value) selects the
//                                embedded network, or keeps the installed one if none is embedded
//   EvalFileSmall   string       optional small net (see use_small_net); "<empty>" (or an empty
//                                value) removes it
//   UCI_ShowWDL     check false  info lines with a score also print "wdl W D L" (per mille)
//   NormalizeEval   check false  "score cp" prints normalized_cp() (+100 = 50% win chance)
// When compiled with MINIMICE_TUNING (CMake option of the same name) every entry of
// kParamDescriptors (search/params.h) is additionally an integer option with its [min, max]
// and default, listed by `uci` and set with search::set_param (the search reads params() directly,
// so a value takes effect at the next search).
//
// `go` arguments: searchmoves <m>..., ponder, wtime, btime, winc, binc, movestogo, depth, nodes,
// mate, movetime, infinite, in any order, each at most once; numeric values must be non-negative
// integers (>= 1 where SearchLimits says so), except that a negative wtime, btime, winc or binc
// is taken as 0. `position ... moves` with no move after it is an empty move list. Without any
// limit at all `go` is rejected ("go requires a limit; use go infinite"). A network must be
// loaded.
class CommandLoop {
   public:
    enum class Status { Continue, Quit, Failed };

    explicit CommandLoop(std::ostream& out, cpu::SimdPath simd_path = cpu::SimdPath::Avx2);
    // Stops a running search and waits for it (no bestmove line is lost).
    ~CommandLoop();
    CommandLoop(const CommandLoop&) = delete;
    CommandLoop& operator=(const CommandLoop&) = delete;

    [[nodiscard]] Status execute(std::string_view line);

    // Installs the network for `eval` and for searches. A running search is stopped and waited
    // for first.
    void set_network(std::shared_ptr<const nnue::Network> net);

    // Blocks until no search is running. engine_entry calls it after the last argv command and
    // when stdin reaches EOF, so scripted `go depth N` runs print their bestmove before exit.
    void wait_for_search();

    [[nodiscard]] const Position& position() const noexcept { return position_; }
    [[nodiscard]] bool chess960() const noexcept { return chess960_; }

   private:
    Status fail(std::string_view command, std::string_view reason);
    // Writes `text` (which must end with a newline) to out_ under out_mutex_ and flushes.
    void emit(std::string_view text);

    Status handle_uci();
    Status handle_isready();
    Status handle_ucinewgame();
    Status handle_position(const std::vector<std::string>& tokens);
    Status handle_go(const std::vector<std::string>& tokens);
    Status handle_stop();
    Status handle_ponderhit();
    Status handle_perft(const std::vector<std::string>& tokens);
    Status handle_eval(const std::vector<std::string>& tokens);
    Status handle_bench(const std::vector<std::string>& tokens);
    Status handle_setoption(const std::vector<std::string>& tokens);

    // Callbacks the pool invokes on its search threads; they format and emit() the lines.
    [[nodiscard]] search::SearchCallbacks make_callbacks();

    std::ostream& out_;
    std::mutex out_mutex_;
    Position position_;
    nnue::Evaluator evaluator_;
    std::shared_ptr<const nnue::Network> net_;
    cpu::SimdPath simd_path_;
    bool chess960_ = false;
    // UCI_ShowWDL / NormalizeEval (search/wdl.h). Read by the search thread's info callback only
    // through a copy taken at `go`, so setoption never races with a running search.
    bool show_wdl_ = false;
    bool normalize_eval_ = false;

    // Declared in this order: the pool references the TT, so the TT is destroyed last.
    search::TranspositionTable tt_;
    search::ThreadPool pool_;
    search::SearchOptions search_options_;
    std::size_t hash_mb_ = search::kDefaultHashMb;
    bool large_pages_ = false;
    // True after a `go infinite` / `go ponder` that has not been converted by ponderhit. Only the
    // command thread touches it. wait_for_search() stops such a search instead of waiting forever.
    bool unbounded_search_ = false;
};

}  // namespace mm::cli
