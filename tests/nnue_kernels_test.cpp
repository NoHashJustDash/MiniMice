// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "fixture_loader.h"
#include "nnue/accumulator.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"

// Tests of the speed-oriented NNUE kernels: the sparse first layer (with the non-zero chunk list
// produced inside the pairwise activation), the fused accumulator kernels for quiet moves,
// captures and castling, the derived first-layer weight layout built at load time and the
// 64-byte alignment of the feature-transformer rows. Every kernel set the CPU can run is
// compared against the dense scalar reference, bit for bit.
namespace mm::test {
namespace {

using NamedKernels = std::pair<std::string, const nnue::KernelSet*>;

// Scalar plus every SIMD kernel set the running CPU can execute (same selection rule as
// NnueTest.SimdMatchesScalarBitForBit; the scalar set is included so that its sparse path is
// checked against its own dense path).
std::vector<NamedKernels> all_kernel_sets() {
    const cpu::Features features = cpu::detect();
    std::vector<NamedKernels> sets;
    sets.emplace_back("scalar", &nnue::scalar_kernels());
    sets.emplace_back("AVX2", &nnue::avx2_kernels());
    if (features.avx512f && features.avx512bw && features.os_zmm) {
        sets.emplace_back("AVX-512", &nnue::avx512_kernels());
        if (features.avx512vnni) {
            sets.emplace_back("AVX-512 VNNI", &nnue::avx512vnni_kernels());
        }
    }
    return sets;
}

struct alignas(64) RowBuffer {
    std::array<std::int16_t, nnue::kFtDim> v{};
};

struct alignas(64) InputBuffer {
    std::array<std::uint8_t, nnue::kActDim> bytes{};
};

struct ChunkList {
    std::array<std::uint32_t, nnue::kInputChunks> chunks{};
    std::uint32_t count = 0;
};

std::uint32_t below(std::mt19937_64& rng, std::uint32_t bound) {
    return static_cast<std::uint32_t>(rng() % bound);
}

std::int16_t in_range16(std::mt19937_64& rng, int lo, int hi) {
    const auto span = static_cast<std::uint32_t>(hi - lo + 1);
    return static_cast<std::int16_t>(lo + static_cast<int>(below(rng, span)));
}

void fill_full_range(std::mt19937_64& rng, RowBuffer& row) {
    for (auto& value : row.v) value = static_cast<std::int16_t>(rng());
}

bool chunk_is_zero(const std::uint8_t* bytes, std::size_t chunk) {
    return (bytes[chunk * 4U] | bytes[chunk * 4U + 1U] | bytes[chunk * 4U + 2U] |
            bytes[chunk * 4U + 3U]) == 0;
}

// Reference scan for the non-zero chunks of an activation buffer.
ChunkList scan_chunks(const std::uint8_t* bytes) {
    ChunkList list;
    for (std::size_t chunk = 0; chunk < nnue::kInputChunks; ++chunk) {
        if (!chunk_is_zero(bytes, chunk)) {
            list.chunks[list.count++] = static_cast<std::uint32_t>(chunk);
        }
    }
    return list;
}

// Random uint8 input in [0, max_value]: each 4-byte chunk is all zero with probability
// zero_percent / 100, and otherwise has at least one non-zero byte.
void fill_input(std::mt19937_64& rng, std::uint32_t zero_percent, std::uint32_t max_value,
                InputBuffer& input) {
    for (std::size_t chunk = 0; chunk < nnue::kInputChunks; ++chunk) {
        std::uint8_t* bytes = input.bytes.data() + chunk * 4U;
        if (below(rng, 100) < zero_percent) {
            std::fill_n(bytes, 4, std::uint8_t{0});
            continue;
        }
        for (std::size_t b = 0; b < 4; ++b) {
            bytes[b] = static_cast<std::uint8_t>(below(rng, max_value + 1U));
        }
        bytes[below(rng, 4)] = static_cast<std::uint8_t>(1U + below(rng, max_value));
    }
}

// A network whose first layer has weights in [-w1_limit, w1_limit] and biases in [b1_lo, b1_hi]
// (the other layers are random and small), with the derived layout built.
std::shared_ptr<const nnue::Network> make_network(std::uint64_t seed, int w1_limit, int b1_lo,
                                                  int b1_hi) {
    auto net = std::make_shared<nnue::Network>();
    std::mt19937_64 rng(seed);
    const auto draw = [&rng](int lo, int hi) {
        return lo + static_cast<int>(below(rng, static_cast<std::uint32_t>(hi - lo + 1)));
    };
    for (auto& stack : net->stacks) {
        for (auto& row : stack.w1) {
            for (auto& w : row) w = static_cast<std::int8_t>(draw(-w1_limit, w1_limit));
        }
        for (auto& b : stack.b1) b = static_cast<std::int32_t>(draw(b1_lo, b1_hi));
        for (auto& row : stack.w2) {
            for (auto& w : row) w = static_cast<std::int8_t>(draw(-40, 40));
        }
        for (auto& b : stack.b2) b = static_cast<std::int32_t>(draw(-512, 1024));
        for (auto& w : stack.w3) w = static_cast<std::int8_t>(draw(-64, 64));
        stack.b3 = static_cast<std::int32_t>(draw(-512, 512));
    }
    net->build_derived_layout();
    return net;
}

Position parse_or_die(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) throw std::runtime_error("bad test FEN '" + fen + "': " + parsed.error());
    return std::move(parsed.value());
}

// ---------------------------------------------------------------------------------------------
// Accumulator kernels
// ---------------------------------------------------------------------------------------------

TEST(NnueKernelsTest, AccumulatorKernelsMatchScalarReference) {
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::mt19937_64 rng(0x1001);

    for (const auto& entry : all_kernel_sets()) {
        const std::string& name = entry.first;
        const nnue::KernelSet& kernels = *entry.second;
        SCOPED_TRACE(name);

        for (int round = 0; round < 16; ++round) {
            RowBuffer src;
            RowBuffer before;
            RowBuffer row0;
            RowBuffer row1;
            RowBuffer row2;
            RowBuffer row3;
            for (RowBuffer* row : {&src, &before, &row0, &row1, &row2, &row3}) {
                fill_full_range(rng, *row);
            }

            // Both destinations start from the same random contents before every call, so lanes
            // a kernel does not write (outside the spans, Quad-4b only) must also agree.
            RowBuffer want = before;
            RowBuffer got = before;
            scalar.ft_add(want.v.data(), src.v.data(), row0.v.data());
            kernels.ft_add(got.v.data(), src.v.data(), row0.v.data());
            ASSERT_EQ(got.v, want.v) << "ft_add";

            want = before;
            got = before;
            scalar.ft_sub(want.v.data(), src.v.data(), row0.v.data());
            kernels.ft_sub(got.v.data(), src.v.data(), row0.v.data());
            ASSERT_EQ(got.v, want.v) << "ft_sub";

            // Quiet move: 1 add, 1 sub.
            want = before;
            got = before;
            scalar.ft_add_sub(want.v.data(), src.v.data(), row0.v.data(), row1.v.data());
            kernels.ft_add_sub(got.v.data(), src.v.data(), row0.v.data(), row1.v.data());
            ASSERT_EQ(got.v, want.v) << "ft_add_sub";

            // Capture: 1 add, 2 subs.
            want = before;
            got = before;
            scalar.ft_add_sub_sub(want.v.data(), src.v.data(), row0.v.data(), row1.v.data(),
                                  row2.v.data());
            kernels.ft_add_sub_sub(got.v.data(), src.v.data(), row0.v.data(), row1.v.data(),
                                   row2.v.data());
            ASSERT_EQ(got.v, want.v) << "ft_add_sub_sub";

            // Castling: 2 adds, 2 subs.
            want = before;
            got = before;
            scalar.ft_add_add_sub_sub(want.v.data(), src.v.data(), row0.v.data(), row1.v.data(),
                                      row2.v.data(), row3.v.data());
            kernels.ft_add_add_sub_sub(got.v.data(), src.v.data(), row0.v.data(), row1.v.data(),
                                       row2.v.data(), row3.v.data());
            ASSERT_EQ(got.v, want.v) << "ft_add_add_sub_sub";

            // dst == src (in place), as used by the refresh cache.
            want = src;
            RowBuffer in_place = src;
            scalar.ft_add_sub_sub(want.v.data(), want.v.data(), row0.v.data(), row1.v.data(),
                                  row2.v.data());
            kernels.ft_add_sub_sub(in_place.v.data(), in_place.v.data(), row0.v.data(),
                                   row1.v.data(), row2.v.data());
            ASSERT_EQ(in_place.v, want.v) << "ft_add_sub_sub in place";

            want = src;
            in_place = src;
            scalar.ft_add_add_sub_sub(want.v.data(), want.v.data(), row0.v.data(), row1.v.data(),
                                      row2.v.data(), row3.v.data());
            kernels.ft_add_add_sub_sub(in_place.v.data(), in_place.v.data(), row0.v.data(),
                                       row1.v.data(), row2.v.data(), row3.v.data());
            ASSERT_EQ(in_place.v, want.v) << "ft_add_add_sub_sub in place";
        }
    }
}

// True for the accumulator lanes the feature-transformer update kernels write (kFtSpans): every
// lane in every build but Quad-4b; there, the trunk lanes [0, 384) and [512, 896).
std::array<bool, nnue::kFtDim> span_lanes() {
    std::array<bool, nnue::kFtDim> in_span{};
    for (std::size_t s = 0; s < nnue::kFtNumSpans; ++s) {
        const nnue::FtSpan& span = nnue::kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) in_span[span.acc_offset + i] = true;
    }
    return in_span;
}

// Equality of the lanes the update kernels own. In a Quad-4b build the band slots are written at
// evaluation, not by the update kernels, so incrementally updated and rebuilt accumulators may
// differ there; in every other build this is equality of the whole half.
::testing::AssertionResult span_lanes_equal(const std::array<std::int16_t, nnue::kFtDim>& got,
                                            const std::array<std::int16_t, nnue::kFtDim>& want) {
    const std::array<bool, nnue::kFtDim> in_span = span_lanes();
    for (std::size_t lane = 0; lane < nnue::kFtDim; ++lane) {
        if (in_span[lane] && got[lane] != want[lane]) {
            return ::testing::AssertionFailure()
                   << "lane " << lane << ": " << got[lane] << " vs " << want[lane];
        }
    }
    return ::testing::AssertionSuccess();
}

struct Term {
    int sign;
    const RowBuffer* row;
};

// Independent restatement of the span rule (architecture.h, kFtSpans): lane i of span s becomes
// src[acc_offset + i] plus the signed row values at row_offset + i, with int16 wrap-around; every
// other lane keeps what `dst_before` held.
RowBuffer span_rule(const RowBuffer& dst_before, const RowBuffer& src,
                    std::initializer_list<Term> terms) {
    RowBuffer out = dst_before;
    for (std::size_t s = 0; s < nnue::kFtNumSpans; ++s) {
        const nnue::FtSpan& span = nnue::kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) {
            int value = src.v[span.acc_offset + i];
            for (const Term& term : terms) value += term.sign * term.row->v[span.row_offset + i];
            out.v[span.acc_offset + i] = static_cast<std::int16_t>(value);
        }
    }
    return out;
}

TEST(NnueKernelsTest, UpdateKernelsWriteExactlyTheSpanLanes) {
    const std::array<bool, nnue::kFtDim> in_span = span_lanes();
    std::size_t covered = 0;
    for (const bool lane_in_span : in_span) covered += lane_in_span ? 1U : 0U;
    EXPECT_EQ(covered, nnue::kFtRowStride);
    if constexpr (nnue::kQuad4b) {
        for (std::size_t lane = 0; lane < nnue::kFtDim; ++lane) {
            const bool trunk =
                lane < nnue::kQ4BandLo ||
                (lane >= nnue::quad4_trunk_slot(nnue::kQ4TrunkHalf) && lane < nnue::kQ4BandHi);
            EXPECT_EQ(in_span[lane], trunk) << "lane " << lane;
        }
        // Row value j goes to accumulator lane quad4_trunk_slot(j).
        for (std::size_t s = 0; s < nnue::kFtNumSpans; ++s) {
            const nnue::FtSpan& span = nnue::kFtSpans[s];
            for (std::size_t i = 0; i < span.length; ++i) {
                ASSERT_EQ(span.acc_offset + i, nnue::quad4_trunk_slot(span.row_offset + i));
            }
        }
    } else {
        EXPECT_EQ(covered, nnue::kFtDim);
    }

    std::mt19937_64 rng(0x1101);
    for (const auto& entry : all_kernel_sets()) {
        SCOPED_TRACE(entry.first);
        const nnue::KernelSet& kernels = *entry.second;
        for (int round = 0; round < 8; ++round) {
            RowBuffer src;
            RowBuffer before;
            RowBuffer row0;
            RowBuffer row1;
            RowBuffer row2;
            RowBuffer row3;
            for (RowBuffer* row : {&src, &before, &row0, &row1, &row2, &row3}) {
                fill_full_range(rng, *row);
            }

            RowBuffer got = before;
            kernels.ft_add(got.v.data(), src.v.data(), row0.v.data());
            ASSERT_EQ(got.v, span_rule(before, src, {{1, &row0}}).v) << "ft_add";

            got = before;
            kernels.ft_sub(got.v.data(), src.v.data(), row0.v.data());
            ASSERT_EQ(got.v, span_rule(before, src, {{-1, &row0}}).v) << "ft_sub";

            got = before;
            kernels.ft_add_sub(got.v.data(), src.v.data(), row0.v.data(), row1.v.data());
            ASSERT_EQ(got.v, span_rule(before, src, {{1, &row0}, {-1, &row1}}).v) << "ft_add_sub";

            got = before;
            kernels.ft_add_sub_sub(got.v.data(), src.v.data(), row0.v.data(), row1.v.data(),
                                   row2.v.data());
            ASSERT_EQ(got.v, span_rule(before, src, {{1, &row0}, {-1, &row1}, {-1, &row2}}).v)
                << "ft_add_sub_sub";

            got = before;
            kernels.ft_add_add_sub_sub(got.v.data(), src.v.data(), row0.v.data(), row1.v.data(),
                                       row2.v.data(), row3.v.data());
            ASSERT_EQ(got.v,
                      span_rule(before, src, {{1, &row0}, {1, &row1}, {-1, &row2}, {-1, &row3}}).v)
                << "ft_add_add_sub_sub";

            // In place (dst == src): the lanes outside the spans keep the source's values.
            got = src;
            kernels.ft_add_sub(got.v.data(), got.v.data(), row0.v.data(), row1.v.data());
            ASSERT_EQ(got.v, span_rule(src, src, {{1, &row0}, {-1, &row1}}).v)
                << "ft_add_sub in place";

            // Explicitly: the in-place call left every lane outside the spans as it was.
            for (std::size_t lane = 0; lane < nnue::kFtDim; ++lane) {
                if (!in_span[lane]) {
                    ASSERT_EQ(got.v[lane], src.v[lane]) << "lane " << lane;
                }
            }
        }
    }
}

// Applies every legal move of `fen` (one ply) to the scratch accumulator of the parent through
// apply_delta_to_perspective and compares with a scratch rebuild of the child, so quiet moves,
// captures, en passant, promotions and castling each go through their fused kernel.
void check_delta_application(const std::string& fen, const nnue::Network& net) {
    for (const auto& entry : all_kernel_sets()) {
        const std::string& name = entry.first;
        const nnue::KernelSet& kernels = *entry.second;
        SCOPED_TRACE(name + " " + fen);

        Position pos = parse_or_die(fen);
        nnue::Accumulator parent;
        nnue::refresh_from_scratch(pos, net, kernels, parent);

        for (const Move move : legal_moves(pos)) {
            const Piece moved = pos.piece_at(move.from());
            pos.make_move(move);
            const nnue::MoveDelta delta =
                nnue::make_move_delta(pos, move, moved, pos.last_captured());
            nnue::Accumulator scratch;
            nnue::refresh_from_scratch(pos, net, kernels, scratch);
            pos.unmake_move(move);

            for (const Color perspective : {Color::White, Color::Black}) {
                const std::size_t p_idx = index(perspective);
                if (delta.refresh[p_idx]) continue;
                nnue::Accumulator child;
                nnue::apply_delta_to_perspective(delta, perspective, net, kernels, parent, child);
                ASSERT_TRUE(span_lanes_equal(child.values[p_idx], scratch.values[p_idx]))
                    << "FT mismatch, perspective " << p_idx << " move " << move.raw();
                ASSERT_EQ(child.psqt[p_idx], scratch.psqt[p_idx])
                    << "PSQT mismatch, perspective " << p_idx << " move " << move.raw();
            }
        }
    }
}

TEST(NnueKernelsTest, MoveDeltasOfEveryShapeMatchScratchRebuild) {
    const auto net = nnue::Network::make_test_random(0x2002);
    const std::vector<std::string> fens = {
        std::string(kStartFen),
        // Kiwipete: captures, castling both ways, en passant targets.
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        // Promotions, with and without captures.
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        // The same position mirrored (black to move, black promotes).
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        // En passant.
        "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
        // Castling with both rooks and a king move across the board.
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    };
    for (const std::string& fen : fens) {
        SCOPED_TRACE(fen);
        ASSERT_NO_FATAL_FAILURE(check_delta_application(fen, *net));
    }
}

TEST(NnueKernelsTest, UnusualDeltaShapesStillApplyCorrectly) {
    // Shapes make_move_delta never produces, but apply_delta_to_perspective accepts: they take
    // the general path that chains the single-row kernels.
    const auto net = nnue::Network::make_test_random(0x3003);
    Position pos = parse_or_die(std::string(kStartFen));
    const std::array<Square, 2> kings = {pos.king_square(Color::White),
                                         pos.king_square(Color::Black)};

    struct Shape {
        std::vector<nnue::PieceChange> added;
        std::vector<nnue::PieceChange> removed;
    };
    const auto make_change = [](Color color, PieceType type, int sq) {
        return nnue::PieceChange{color, type, static_cast<Square>(sq)};
    };
    std::vector<Shape> shapes;
    // 1 add, 0 removes.
    shapes.push_back(Shape{{make_change(Color::White, PieceType::Knight, 27)}, {}});
    // 0 adds, 1 remove.
    shapes.push_back(Shape{{}, {make_change(Color::Black, PieceType::Rook, 36)}});
    // 2 adds, 1 remove.
    shapes.push_back(Shape{{make_change(Color::White, PieceType::Bishop, 18),
                            make_change(Color::Black, PieceType::Queen, 45)},
                           {make_change(Color::White, PieceType::Pawn, 9)}});
    // 1 add, 2 removes with different colours and types.
    shapes.push_back(Shape{{make_change(Color::White, PieceType::Pawn, 30)},
                           {make_change(Color::Black, PieceType::Pawn, 33),
                            make_change(Color::White, PieceType::Rook, 40)}});

    for (const auto& entry : all_kernel_sets()) {
        const std::string& name = entry.first;
        const nnue::KernelSet& kernels = *entry.second;
        SCOPED_TRACE(name);

        nnue::Accumulator parent;
        nnue::refresh_from_scratch(pos, *net, kernels, parent);

        for (const Shape& shape : shapes) {
            nnue::MoveDelta delta;
            delta.king_after = kings;
            for (const nnue::PieceChange& change : shape.added) {
                delta.added[delta.num_added++] = change;
            }
            for (const nnue::PieceChange& change : shape.removed) {
                delta.removed[delta.num_removed++] = change;
            }

            for (const Color perspective : {Color::White, Color::Black}) {
                const std::size_t p_idx = index(perspective);
                const Square ksq = kings[p_idx];
                const auto row_of = [&](const nnue::PieceChange& change) {
                    return nnue::feature_index(perspective, ksq, change.color, change.type,
                                               change.sq);
                };

                std::array<std::int16_t, nnue::kFtDim> want_values = parent.values[p_idx];
                std::array<std::int32_t, nnue::kNumStacks> want_psqt = parent.psqt[p_idx];
                // Row value span.row_offset + i feeds accumulator lane span.acc_offset + i (one
                // span covering the whole row in every build but Quad-4b).
                const auto apply_row = [&](std::size_t feat, int sign) {
                    const std::int16_t* row = net->ft_row(feat);
                    for (std::size_t sp = 0; sp < nnue::kFtNumSpans; ++sp) {
                        const nnue::FtSpan& span = nnue::kFtSpans[sp];
                        for (std::size_t i = 0; i < span.length; ++i) {
                            std::int16_t& lane = want_values[span.acc_offset + i];
                            lane = static_cast<std::int16_t>(lane +
                                                             sign * row[span.row_offset + i]);
                        }
                    }
                };
                for (const nnue::PieceChange& change : shape.added) {
                    const std::size_t feat = row_of(change);
                    apply_row(feat, 1);
                    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
                        want_psqt[s] += net->psqt_row(feat)[s];
                    }
                }
                for (const nnue::PieceChange& change : shape.removed) {
                    const std::size_t feat = row_of(change);
                    apply_row(feat, -1);
                    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
                        want_psqt[s] -= net->psqt_row(feat)[s];
                    }
                }

                nnue::Accumulator child;
                nnue::apply_delta_to_perspective(delta, perspective, *net, kernels, parent, child);
                ASSERT_TRUE(span_lanes_equal(child.values[p_idx], want_values));
                ASSERT_EQ(child.psqt[p_idx], want_psqt);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Pairwise activation with the non-zero chunk list
// ---------------------------------------------------------------------------------------------

// Fills an accumulator row so that each output chunk (4 consecutive outputs of a half) is all
// zero with probability zero_percent / 100: a "zero" chunk has its first operands <= 0, a
// "non-zero" chunk has one output saturated at 127 and the other three random.
// Output i of a row is built from row.v[i] and row.v[i + kHalfFtDim].
void fill_accumulator_row(std::mt19937_64& rng, std::uint32_t zero_percent, RowBuffer& row) {
    for (std::size_t chunk = 0; chunk < nnue::kHalfFtDim / 4; ++chunk) {
        const std::size_t first = chunk * 4U;
        const bool zero_chunk = below(rng, 100) < zero_percent;
        for (std::size_t lane = 0; lane < 4; ++lane) {
            std::int16_t& a = row.v[first + lane];
            std::int16_t& b = row.v[first + lane + nnue::kHalfFtDim];
            if (zero_chunk) {
                a = in_range16(rng, -300, 0);
                b = in_range16(rng, -100, 700);
            } else if (lane == 0) {
                a = in_range16(rng, 300, 600);
                b = in_range16(rng, 300, 600);
            } else {
                a = in_range16(rng, -100, 700);
                b = in_range16(rng, -100, 700);
            }
        }
    }
}

TEST(NnueKernelsTest, SparseActivationMatchesDenseAndListsNonzeroChunks) {
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::mt19937_64 rng(0x4004);

    for (const auto& entry : all_kernel_sets()) {
        const std::string& name = entry.first;
        const nnue::KernelSet& kernels = *entry.second;

        for (const std::uint32_t zero_percent : {0U, 50U, 90U, 100U}) {
            SCOPED_TRACE(name + " zero% " + std::to_string(zero_percent));
            for (int round = 0; round < 8; ++round) {
                RowBuffer stm;
                RowBuffer nstm;
                fill_accumulator_row(rng, zero_percent, stm);
                fill_accumulator_row(rng, zero_percent, nstm);

                InputBuffer want;
                scalar.pairwise_activate(stm.v.data(), nstm.v.data(), want.bytes.data());
                const ChunkList want_list = scan_chunks(want.bytes.data());

                InputBuffer got;
                alignas(64) std::array<std::uint32_t, nnue::kInputChunks> got_chunks;
                const std::uint32_t got_count = kernels.pairwise_activate_sparse(
                    stm.v.data(), nstm.v.data(), got.bytes.data(), got_chunks.data());

                ASSERT_EQ(got.bytes, want.bytes);
                ASSERT_EQ(got_count, want_list.count);
                for (std::uint32_t n = 0; n < got_count; ++n) {
                    ASSERT_EQ(got_chunks[n], want_list.chunks[n]) << "list entry " << n;
                }
                if (zero_percent == 100U) {
                    EXPECT_EQ(got_count, 0U);
                }
                if (zero_percent == 0U) {
                    EXPECT_GT(got_count, nnue::kInputChunks * 9U / 10U);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sparse first layer
// ---------------------------------------------------------------------------------------------

void check_sparse_layer(const nnue::Network& net, const std::string& net_name) {
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::mt19937_64 rng(0x5005);

    for (const auto& entry : all_kernel_sets()) {
        const std::string& name = entry.first;
        const nnue::KernelSet& kernels = *entry.second;

        for (const std::uint32_t zero_percent : {0U, 50U, 90U, 100U}) {
            SCOPED_TRACE(name + " " + net_name + " zero% " + std::to_string(zero_percent));
            for (std::size_t stack_idx = 0; stack_idx < nnue::kNumStacks; ++stack_idx) {
                const nnue::StackWeights& stack = net.stacks[stack_idx];
                for (int round = 0; round < 4; ++round) {
                    InputBuffer input;
                    fill_input(rng, zero_percent, static_cast<std::uint32_t>(nnue::kActMax),
                               input);
                    const ChunkList list = scan_chunks(input.bytes.data());

                    const std::int32_t want = scalar.eval_stack(input.bytes.data(), stack);
                    const std::int32_t got = kernels.eval_stack_sparse(
                        input.bytes.data(), list.chunks.data(), list.count, stack);
                    ASSERT_EQ(got, want) << "stack " << stack_idx << " round " << round
                                         << " nonzero chunks " << list.count;
                }
            }
        }
    }
}

TEST(NnueKernelsTest, SparseFirstLayerMatchesDenseScalarOnRandomInputs) {
    const auto random_net = nnue::Network::make_test_random(0x6006);
    ASSERT_NO_FATAL_FAILURE(check_sparse_layer(*random_net, "test net"));

    // Small weights and positive biases keep the 16 first-layer sums inside the clamp range, so
    // the comparison sees the exact sums instead of a saturated 0 / 127.
    const auto in_range_net = make_network(0x7007, 6, 0, 6000);
    ASSERT_NO_FATAL_FAILURE(check_sparse_layer(*in_range_net, "in-range net"));

    // Full-range int8 weights (never -128, as the loader enforces).
    const auto wide_net = make_network(0x8008, 127, -2048, 2048);
    ASSERT_NO_FATAL_FAILURE(check_sparse_layer(*wide_net, "full-range net"));
}

TEST(NnueKernelsTest, SparseFirstLayerIsExactAtMaximumMagnitudes) {
    // Every input byte 127 and every weight 127: each byte pair sums to 32,258 (the largest
    // value the 16-bit maddubs stage can see, below its saturation point) and each output to
    // 16,516,096. The bias moves the sum into the unclamped range, output j to 10 + 7 j.
    auto net = std::make_shared<nnue::Network>();
    constexpr std::int32_t kMaxDot =
        static_cast<std::int32_t>(nnue::kActDim) * nnue::kActMax * nnue::kActMax;
    for (auto& stack : net->stacks) {
        for (auto& row : stack.w1) row.fill(std::int8_t{127});
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            stack.b1[j] = -kMaxDot + (10 + 7 * static_cast<std::int32_t>(j)) * nnue::kQb;
        }
        for (auto& row : stack.w2) row.fill(std::int8_t{3});
        stack.w3.fill(std::int8_t{5});
    }
    net->build_derived_layout();

    InputBuffer input;
    input.bytes.fill(static_cast<std::uint8_t>(nnue::kActMax));
    const ChunkList list = scan_chunks(input.bytes.data());
    ASSERT_EQ(list.count, nnue::kInputChunks);

    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    const std::int32_t want = scalar.eval_stack(input.bytes.data(), net->stacks[0]);
    for (const auto& entry : all_kernel_sets()) {
        SCOPED_TRACE(entry.first);
        const std::int32_t got = entry.second->eval_stack_sparse(
            input.bytes.data(), list.chunks.data(), list.count, net->stacks[0]);
        ASSERT_EQ(got, want);
    }
}

// ---------------------------------------------------------------------------------------------
// Real activations from random positions, end to end
// ---------------------------------------------------------------------------------------------

TEST(NnueKernelsTest, SparsePipelineMatchesDenseScalarOnRandomPositions) {
    const auto net = nnue::Network::make_test_random(0x9009);
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::mt19937_64 rng(0xa00a);

    std::vector<std::string> fens;
    for (const char* file : {"perft_standard.txt", "perft_chess960.txt"}) {
        for (const auto& entry : load_perft_fixture(file)) fens.push_back(entry.fen);
    }
    ASSERT_FALSE(fens.empty());

    std::size_t positions_checked = 0;
    for (const std::string& fen : fens) {
        Position pos = parse_or_die(fen);
        for (int ply = 0; ply < 6; ++ply) {
            nnue::Accumulator reference_acc;
            nnue::refresh_from_scratch(pos, *net, scalar, reference_acc);
            const Color stm = pos.side_to_move();
            const Color nstm = opposite(stm);
            const std::size_t stack_idx =
                nnue::piece_count_stack(std::popcount(pos.occupancy()));

            // Dense scalar reference of the whole network.
            InputBuffer dense_input;
            scalar.pairwise_activate(reference_acc.values[index(stm)].data(),
                                     reference_acc.values[index(nstm)].data(),
                                     dense_input.bytes.data());
            const std::int32_t want_raw =
                scalar.eval_stack(dense_input.bytes.data(), net->stacks[stack_idx]);
            const nnue::EvalResult want = nnue::evaluate_accumulator(pos, reference_acc, *net, scalar);

            for (const auto& entry : all_kernel_sets()) {
                const nnue::KernelSet& kernels = *entry.second;
                SCOPED_TRACE(entry.first + " " + pos.fen());

                nnue::Accumulator acc;
                nnue::refresh_from_scratch(pos, *net, kernels, acc);
                ASSERT_EQ(acc.values, reference_acc.values);

                InputBuffer input;
                alignas(64) std::array<std::uint32_t, nnue::kInputChunks> chunks;
                const std::uint32_t count = kernels.pairwise_activate_sparse(
                    acc.values[index(stm)].data(), acc.values[index(nstm)].data(),
                    input.bytes.data(), chunks.data());
                ASSERT_EQ(input.bytes, dense_input.bytes);
                const std::int32_t got_raw =
                    kernels.eval_stack_sparse(input.bytes.data(), chunks.data(), count,
                                              net->stacks[stack_idx]);
                ASSERT_EQ(got_raw, want_raw);

                const nnue::EvalResult got = nnue::evaluate_accumulator(pos, acc, *net, kernels);
                ASSERT_EQ(got.score_cp, want.score_cp);
                ASSERT_EQ(got.stack_index, want.stack_index);
            }
            ++positions_checked;

            const MoveList moves = legal_moves(pos);
            if (moves.empty()) break;
            pos.make_move(moves[below(rng, static_cast<std::uint32_t>(moves.size()))]);
        }
    }
    EXPECT_GT(positions_checked, fens.size());
}

// ---------------------------------------------------------------------------------------------
// Network layout and alignment
// ---------------------------------------------------------------------------------------------

TEST(NnueKernelsTest, LoadBuildsTheDerivedLayoutLikeMakeTestRandom) {
    const auto made = nnue::Network::make_test_random(0xb00b);
    ASSERT_TRUE(made->has_derived_layout());

    const std::vector<std::uint8_t> bytes = made->serialize();
    auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_TRUE(loaded) << loaded.error();
    const nnue::Network& net = *loaded.value();
    ASSERT_TRUE(net.has_derived_layout());

    // The derived layout is not part of the file format: re-serializing gives the same bytes.
    EXPECT_EQ(net.serialize(), bytes);

    std::size_t differing_vs_made = 0;
    std::size_t differing_vs_formula = 0;
    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        const nnue::StackWeights& stack = net.stacks[s];
        if (stack.w1_cols != made->stacks[s].w1_cols) ++differing_vs_made;
        for (std::size_t chunk = 0; chunk < nnue::kInputChunks; ++chunk) {
            for (std::size_t out = 0; out < nnue::kL1Dim; ++out) {
                for (std::size_t b = 0; b < 4; ++b) {
                    // Independent restatement of the documented layout: column `chunk` is 64
                    // bytes, 4 bytes per output.
                    const std::int8_t expected = stack.w1[out][chunk * 4U + b];
                    if (stack.w1_cols[chunk * 64U + out * 4U + b] != expected) {
                        ++differing_vs_formula;
                    }
                }
            }
        }
    }
    EXPECT_EQ(differing_vs_made, 0U);
    EXPECT_EQ(differing_vs_formula, 0U);

    // A network assembled by hand has no layout until it is built.
    const auto by_hand = std::make_unique<nnue::Network>();
    EXPECT_FALSE(by_hand->has_derived_layout());
    by_hand->stacks[3].w1[5][4U * 17U + 2U] = 9;
    by_hand->build_derived_layout();
    EXPECT_TRUE(by_hand->has_derived_layout());
    EXPECT_EQ(by_hand->stacks[3].w1_cols[17U * 64U + 5U * 4U + 2U], 9);
    EXPECT_EQ(by_hand->stacks[3].w1_cols[nnue::StackWeights::w1_col_index(17, 5, 2)], 9);
}

TEST(NnueKernelsTest, FeatureTransformerRowsAreCacheLineAligned) {
    const auto net = nnue::Network::make_test_random(0xc00c);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(net->ft_weights.data()) % 64U, 0U);
    for (const std::size_t feature : {std::size_t{0}, std::size_t{1}, std::size_t{767},
                                      std::size_t{768}, nnue::kNumFeatures - 1U}) {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->ft_row(feature)) % 64U, 0U) << feature;
    }
    for (const nnue::StackWeights& stack : net->stacks) {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(stack.w1_cols.data()) % 64U, 0U);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(stack.b1.data()) % 64U, 0U);
    }
}

TEST(NnueKernelsTest, WeightTablesAreAlignedForTheirRowReads) {
    const auto net = nnue::Network::make_test_random(0xc11c);
    // The feature-transformer table is a large block: aligned to kLargeBlockAlignment, so no
    // 2,048-byte row crosses a 4 KiB page.
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->ft_weights.data()) %
                  nnue::kLargeBlockAlignment,
              0U);
    // PSQT rows (32 bytes) never cross a cache line.
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->psqt_weights.data()) % 64U, 0U);
    if constexpr (nnue::kQuad4) {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->q4_weights.data()) %
                      nnue::kLargeBlockAlignment,
                  0U);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->q4_psqt.data()) % 64U, 0U);
    }
    if constexpr (nnue::kQuad4b) {
        // Every 64-byte band row is one cache line.
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->q4b_weights.data()) % 64U, 0U);
        for (const std::size_t band_row :
             {std::size_t{0}, std::size_t{1}, nnue::kQ4bPairBase, nnue::kQ4bRows - 1U}) {
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->q4b_row(band_row)) % 64U, 0U)
                << band_row;
        }
        // Piece rows are kFtRowStride = 768 values (1,536 bytes), still 64-byte aligned.
        EXPECT_EQ(net->ft_weights.size(), nnue::kNumInputFeatures * nnue::kFtRowStride);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(net->ft_row(nnue::kNumFeatures - 1U)) % 64U,
                  0U);
    } else {
        EXPECT_TRUE(net->q4b_weights.empty());
    }
}

// The pairwise activation at the edges of the int16 range and of the clamp, every pair of edge
// values in both operands, against the scalar kernel (dense and sparse forms of every set).
TEST(NnueKernelsTest, ActivationMatchesScalarAtEdgeValues) {
    constexpr std::array<std::int16_t, 16> kEdges = {-32768, -32767, -256, -255, -1, 0,   1,
                                                     2,      127,    128,  254,  255, 256, 511,
                                                     32766,  32767};
    const nnue::KernelSet& scalar = nnue::scalar_kernels();

    // Lane i of the first half and lane i + kHalfFtDim pair up; each row covers every
    // (a, b) combination of the edge values, repeated to fill the row.
    RowBuffer stm;
    RowBuffer nstm;
    for (std::size_t i = 0; i < nnue::kHalfFtDim; ++i) {
        const std::size_t combo = i % (kEdges.size() * kEdges.size());
        stm.v[i] = kEdges[combo / kEdges.size()];
        stm.v[i + nnue::kHalfFtDim] = kEdges[combo % kEdges.size()];
        nstm.v[i] = kEdges[combo % kEdges.size()];
        nstm.v[i + nnue::kHalfFtDim] = kEdges[combo / kEdges.size()];
    }

    InputBuffer want;
    scalar.pairwise_activate(stm.v.data(), nstm.v.data(), want.bytes.data());
    const ChunkList want_list = scan_chunks(want.bytes.data());

    for (const auto& entry : all_kernel_sets()) {
        SCOPED_TRACE(entry.first);
        InputBuffer dense;
        entry.second->pairwise_activate(stm.v.data(), nstm.v.data(), dense.bytes.data());
        ASSERT_EQ(dense.bytes, want.bytes);

        InputBuffer sparse;
        alignas(64) std::array<std::uint32_t, nnue::kInputChunks> chunks;
        const std::uint32_t count = entry.second->pairwise_activate_sparse(
            stm.v.data(), nstm.v.data(), sparse.bytes.data(), chunks.data());
        ASSERT_EQ(sparse.bytes, want.bytes);
        ASSERT_EQ(count, want_list.count);
        for (std::uint32_t n = 0; n < count; ++n) {
            ASSERT_EQ(chunks[n], want_list.chunks[n]) << "list entry " << n;
        }
    }
}

// Layers 2 and 3 with full-range int8 weights and wide biases (the existing networks keep the
// second layer's weights small), dense and sparse first layer, against the scalar kernel.
TEST(NnueKernelsTest, OutputLayersMatchScalarWithFullRangeWeights) {
    auto net = std::make_shared<nnue::Network>();
    std::mt19937_64 rng(0xd00d);
    const auto draw = [&rng](int lo, int hi) {
        return lo + static_cast<int>(below(rng, static_cast<std::uint32_t>(hi - lo + 1)));
    };
    for (auto& stack : net->stacks) {
        for (auto& row : stack.w1) {
            for (auto& w : row) w = static_cast<std::int8_t>(draw(-20, 20));
        }
        for (auto& b : stack.b1) b = static_cast<std::int32_t>(draw(-4000, 8000));
        for (auto& row : stack.w2) {
            for (auto& w : row) w = static_cast<std::int8_t>(draw(-127, 127));
        }
        for (auto& b : stack.b2) b = static_cast<std::int32_t>(draw(-200000, 200000));
        for (auto& w : stack.w3) w = static_cast<std::int8_t>(draw(-127, 127));
        stack.b3 = static_cast<std::int32_t>(draw(-100000, 100000));
    }
    net->build_derived_layout();

    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    for (int round = 0; round < 64; ++round) {
        InputBuffer input;
        fill_input(rng, 50U, static_cast<std::uint32_t>(nnue::kActMax), input);
        const ChunkList list = scan_chunks(input.bytes.data());
        const nnue::StackWeights& stack =
            net->stacks[static_cast<std::size_t>(round) % nnue::kNumStacks];
        const std::int32_t want = scalar.eval_stack(input.bytes.data(), stack);
        for (const auto& entry : all_kernel_sets()) {
            SCOPED_TRACE(entry.first + " round " + std::to_string(round));
            ASSERT_EQ(entry.second->eval_stack(input.bytes.data(), stack), want);
            ASSERT_EQ(entry.second->eval_stack_sparse(input.bytes.data(), list.chunks.data(),
                                                      list.count, stack),
                      want);
        }
    }
}

}  // namespace
}  // namespace mm::test
