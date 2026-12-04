// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "trainer/binpack_loader.h"
#include "trainer/data_loader.h"
#include "trainer/model_cpu.h"
#include "util/result.h"

namespace mm::trainer {

enum class SourceKind : std::uint8_t { Binpack, Mmdata };

// One training data source: a path specification and its share of every batch.
//   Binpack: a .binpack file, a directory (every *.binpack inside), a glob in the file name
//            ("dir/*.q.binpack"), or a comma-separated list of those.
//   Mmdata:  a single converted .mmdata file.
struct SourceSpec {
    std::string spec;
    double weight = 1.0;
    SourceKind kind = SourceKind::Binpack;
};

// Parses "path:weight; path:weight; ...". The weight is optional (default 1) and must be > 0. A
// ":" suffix that is not a number belongs to the path. The kind follows the ".mmdata" extension.
[[nodiscard]] Result<std::vector<SourceSpec>> parse_source_list(const std::string& text);

// Expands a binpack specification to concrete file paths. Items of a comma-separated list keep
// their order; the files found through a directory or a glob are sorted by name.
[[nodiscard]] Result<std::vector<std::string>> expand_binpack_spec(const std::string& spec);

// Splits batch_size over the sources in proportion to their weights: round(weight / sum * batch),
// then the largest share absorbs the rounding difference so the shares add up to batch_size.
[[nodiscard]] Result<std::vector<std::size_t>> split_batch_shares(
    const std::vector<SourceSpec>& sources, std::size_t batch_size);

// Draws every batch from several sources at the configured proportions. Each source has its own
// loader (own shuffle buffer, own seed). With one source it forwards to that loader unchanged, so
// the batch stream equals that of the plain BinpackLoader / DatasetLoader with the same options.
class MixedLoader {
   public:
    struct Options {
        std::vector<SourceSpec> sources;
        std::size_t batch_size = 16384;
        std::size_t shuffle_capacity = 524288;
        std::uint64_t seed = 0x123456789abcdef0ULL;
        bool cycle = true;
        BinpackLoader::Options binpack;  // template; paths, batch size, seed are set per source
        float mmdata_weight = 0.75f;     // DatasetLoader::Options::bt4_weight
        // true: a validation_file that is not among the paths of a source is an error (single
        // source behaviour). false: that source simply trains on every block.
        bool strict_validation_file = true;
    };

    MixedLoader() = default;
    ~MixedLoader();

    MixedLoader(const MixedLoader&) = delete;
    MixedLoader& operator=(const MixedLoader&) = delete;

    [[nodiscard]] Result<void> start(const Options& options);
    void stop();

    // Pops the next batch of exactly batch_size positions (sum of the source shares).
    [[nodiscard]] bool next_batch(SparseBatch& out);

    [[nodiscard]] double consumer_wait_seconds() const noexcept;
    [[nodiscard]] const std::string& error() const noexcept { return error_; }
    [[nodiscard]] const std::string& description() const noexcept { return description_; }

    // Sums the statistics of all binpack sources; false if there is none.
    [[nodiscard]] bool binpack_stats(BinpackLoader::Stats& out) const noexcept;

   private:
    struct Source {
        std::size_t share = 0;
        std::unique_ptr<BinpackLoader> binpack;
        std::unique_ptr<DatasetLoader> mmdata;
    };

    std::vector<Source> sources_;
    std::string error_;
    std::string description_;
};

}  // namespace mm::trainer
