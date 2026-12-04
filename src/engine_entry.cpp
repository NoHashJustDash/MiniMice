// SPDX-License-Identifier: AGPL-3.0-or-later
#include "engine_entry.h"

#include <exception>
#include <iostream>
#include <string>
#include <utility>

#include "board/attacks.h"
#include "cli/command_loop.h"
#include "nnue/network.h"

namespace mm {
namespace {

int run_commands(int argc, char** argv, const cpu::Features& features) {
    attacks::initialize();

#if MINIMICE_ATTACKS_PEXT
    // The engine still plays correctly; it only runs slower than a magic-multiply build.
    if (features.slow_pext) {
        std::cout << "info string this CPU runs PEXT slowly (AMD before Zen 3); a build with "
                     "MINIMICE_ATTACKS_PEXT=0 is faster here\n";
        std::cout.flush();
    }
#endif

    cli::CommandLoop loop(std::cout, cpu::best_path(features));

    if (const auto embedded = nnue::embedded_network_bytes(); !embedded.empty()) {
        auto loaded = nnue::Network::load_from_bytes(embedded);
        if (!loaded) {
            std::cout << "info string CRITICAL ERROR startup: embedded network invalid ("
                      << loaded.error() << ")\n";
            std::cout.flush();
            return 1;
        }
        loop.set_network(std::move(loaded.value()));
    }

    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            const auto status = loop.execute(argv[i]);
            if (status == cli::CommandLoop::Status::Failed) return 1;
            if (status == cli::CommandLoop::Status::Quit) return 0;
        }
        loop.wait_for_search();
        return 0;
    }

    // The search runs on the thread pool, so this loop keeps reading and `stop`, `ponderhit`
    // and `isready` are handled while it runs.
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto status = loop.execute(line);
        if (status == cli::CommandLoop::Status::Failed) return 1;
        if (status == cli::CommandLoop::Status::Quit) return 0;
    }
    loop.wait_for_search();
    return 0;
}

}  // namespace

int run_engine(int argc, char** argv, const cpu::Features& features) {
    // An exception on the command thread (table set-up, thread or memory allocation, a failed
    // network install) ends the engine with the usual loud error line instead of std::terminate.
    // The command loop is destroyed during unwinding, which stops and joins any running search.
    try {
        return run_commands(argc, argv, features);
    } catch (const std::exception& error) {
        std::cout << "info string CRITICAL ERROR engine: " << error.what() << '\n';
        std::cout.flush();
        return 1;
    }
}

}  // namespace mm
