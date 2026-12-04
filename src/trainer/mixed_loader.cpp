// SPDX-License-Identifier: AGPL-3.0-or-later
#include "trainer/mixed_loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <utility>

namespace mm::trainer {
namespace {

namespace fs = std::filesystem;

std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool has_wildcard(const std::string& text) {
    return text.find_first_of("*?") != std::string::npos;
}

// Simple wildcard match: '*' = any run of characters, '?' = any single character.
bool wildcard_match(const std::string& pattern, const std::string& text) {
    std::size_t p = 0;
    std::size_t t = 0;
    std::size_t star = std::string::npos;
    std::size_t mark = 0;
    while (t < text.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

std::uint64_t source_seed(std::uint64_t seed, std::size_t index) noexcept {
    // Source 0 keeps the plain seed so a single source behaves like the plain loader.
    return index == 0 ? seed : seed ^ (static_cast<std::uint64_t>(index) * 0xd1b54a32d192ed03ULL);
}

}  // namespace

Result<std::vector<SourceSpec>> parse_source_list(const std::string& text) {
    using Out = Result<std::vector<SourceSpec>>;
    std::vector<SourceSpec> sources;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t semi = text.find(';', start);
        const std::size_t end = semi == std::string::npos ? text.size() : semi;
        const std::string entry = trim(text.substr(start, end - start));
        const bool last_entry = semi == std::string::npos;
        start = end + 1;
        if (entry.empty()) {
            if (last_entry) break;  // a trailing ';' is fine
            return Out::fail("source list has an empty entry: '" + text + "'");
        }

        SourceSpec source;
        source.spec = entry;
        const std::size_t colon = entry.rfind(':');
        if (colon != std::string::npos) {
            const std::string tail = trim(entry.substr(colon + 1));
            if (!tail.empty()) {
                char* parse_end = nullptr;
                const double weight = std::strtod(tail.c_str(), &parse_end);
                if (parse_end != nullptr && *parse_end == '\0') {
                    if (!(weight > 0.0) || !std::isfinite(weight)) {
                        return Out::fail("source weight must be > 0: '" + entry + "'");
                    }
                    source.weight = weight;
                    source.spec = trim(entry.substr(0, colon));
                }
            }
        }
        if (source.spec.empty()) return Out::fail("source entry has no path: '" + entry + "'");
        source.kind = ends_with(lower(source.spec), ".mmdata") ? SourceKind::Mmdata
                                                               : SourceKind::Binpack;
        if (source.kind == SourceKind::Mmdata && source.spec.find(',') != std::string::npos) {
            return Out::fail(".mmdata source takes exactly one file: '" + source.spec + "'");
        }
        sources.push_back(std::move(source));
        if (last_entry) break;
    }
    if (sources.empty()) return Out::fail("source list is empty");
    return Out::ok(std::move(sources));
}

Result<std::vector<std::string>> expand_binpack_spec(const std::string& spec) {
    using Out = Result<std::vector<std::string>>;
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= spec.size()) {
        const std::size_t comma = spec.find(',', start);
        const std::size_t end = comma == std::string::npos ? spec.size() : comma;
        const std::string item = trim(spec.substr(start, end - start));
        if (item.empty()) return Out::fail("binpack source has an empty entry: '" + spec + "'");
        start = end + 1;

        std::error_code ec;
        if (has_wildcard(item)) {
            const fs::path pattern_path(item);
            fs::path dir = pattern_path.parent_path();
            if (dir.empty()) dir = ".";
            const std::string pattern = pattern_path.filename().string();
            if (has_wildcard(dir.string())) {
                return Out::fail("wildcards are supported in the file name only: '" + item + "'");
            }
            std::vector<std::string> found;
            for (fs::directory_iterator it(dir, ec), stop; !ec && it != stop; it.increment(ec)) {
                if (!it->is_regular_file(ec)) continue;
                const std::string name = it->path().filename().string();
                if (wildcard_match(pattern, name)) found.push_back((dir / name).string());
            }
            if (ec) return Out::fail("cannot list " + dir.string() + ": " + ec.message());
            if (found.empty()) return Out::fail("no files match '" + item + "'");
            std::sort(found.begin(), found.end());
            out.insert(out.end(), found.begin(), found.end());
        } else if (fs::is_directory(item, ec)) {
            std::vector<std::string> found;
            for (fs::directory_iterator it(item, ec), stop; !ec && it != stop; it.increment(ec)) {
                if (!it->is_regular_file(ec)) continue;
                if (lower(it->path().extension().string()) == ".binpack") {
                    found.push_back((fs::path(item) / it->path().filename()).string());
                }
            }
            if (ec) return Out::fail("cannot list " + item + ": " + ec.message());
            if (found.empty()) return Out::fail("no .binpack files in directory '" + item + "'");
            std::sort(found.begin(), found.end());
            out.insert(out.end(), found.begin(), found.end());
        } else {
            out.push_back(item);  // a plain file; opening it reports a missing file
        }
        if (comma == std::string::npos) break;
    }
    if (out.empty()) return Out::fail("binpack source expands to no files: '" + spec + "'");
    return Out::ok(std::move(out));
}

Result<std::vector<std::size_t>> split_batch_shares(const std::vector<SourceSpec>& sources,
                                                    std::size_t batch_size) {
    using Out = Result<std::vector<std::size_t>>;
    if (sources.empty()) return Out::fail("no data sources");
    if (sources.size() > batch_size) return Out::fail("more data sources than batch positions");
    double sum = 0.0;
    for (const auto& source : sources) {
        if (!(source.weight > 0.0)) return Out::fail("source weight must be > 0");
        sum += source.weight;
    }
    std::vector<std::size_t> shares(sources.size(), 0);
    std::size_t total = 0;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const double exact = sources[i].weight / sum * static_cast<double>(batch_size);
        shares[i] = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(exact)));
        total += shares[i];
    }
    // Fix the rounding on the largest share.
    const std::size_t largest = static_cast<std::size_t>(
        std::max_element(shares.begin(), shares.end()) - shares.begin());
    if (total > batch_size) {
        const std::size_t excess = total - batch_size;
        if (shares[largest] <= excess) return Out::fail("cannot split batch over the sources");
        shares[largest] -= excess;
    } else {
        shares[largest] += batch_size - total;
    }
    return Out::ok(std::move(shares));
}

MixedLoader::~MixedLoader() { stop(); }

Result<void> MixedLoader::start(const Options& options) {
    stop();
    sources_.clear();
    error_.clear();
    description_.clear();

    auto shares = split_batch_shares(options.sources, options.batch_size);
    if (!shares) return Result<void>::fail(shares.error());

    for (std::size_t i = 0; i < options.sources.size(); ++i) {
        const SourceSpec& spec = options.sources[i];
        Source source;
        source.share = shares.value()[i];
        const std::size_t shuffle = std::max(options.shuffle_capacity, source.share);
        const std::uint64_t seed = source_seed(options.seed, i);
        std::string part;

        if (spec.kind == SourceKind::Binpack) {
            auto paths = expand_binpack_spec(spec.spec);
            if (!paths) {
                stop();
                return Result<void>::fail(paths.error());
            }
            BinpackLoader::Options bo = options.binpack;
            bo.paths = paths.value();
            bo.batch_size = source.share;
            bo.shuffle_capacity = shuffle;
            bo.seed = seed;
            bo.cycle = options.cycle;
            if (!bo.validation_file.empty() && !options.strict_validation_file) {
                // Match the validation file against this source's files, tolerating different
                // spellings of the same path.
                const fs::path wanted = fs::path(bo.validation_file).lexically_normal();
                bool found = false;
                for (const auto& p : bo.paths) {
                    if (fs::path(p).lexically_normal() == wanted) {
                        bo.validation_file = p;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    bo.validation_file.clear();
                    bo.validation_blocks = 0;
                }
            }
            source.binpack = std::make_unique<BinpackLoader>();
            if (auto r = source.binpack->start(bo); !r) {
                stop();
                return Result<void>::fail(r.error());
            }
            part = std::to_string(bo.paths.size()) + " binpack files, " +
                   std::to_string(source.binpack->training_blocks()) + " training blocks";
        } else {
            DatasetLoader::Options mo;
            mo.path = spec.spec;
            mo.batch_size = source.share;
            mo.shuffle_capacity = shuffle;
            mo.bt4_weight = options.mmdata_weight;
            mo.seed = seed;
            mo.cycle = options.cycle;
            source.mmdata = std::make_unique<DatasetLoader>();
            if (auto r = source.mmdata->start(mo); !r) {
                stop();
                return Result<void>::fail(r.error());
            }
            part = std::to_string(source.mmdata->dataset_records()) + " positions";
        }

        if (options.sources.size() == 1) {
            description_ = part;
        } else {
            if (!description_.empty()) description_ += "; ";
            description_ += "source " + std::to_string(i + 1) + " (" +
                            std::to_string(source.share) + "/" +
                            std::to_string(options.batch_size) + " per batch): " + part;
        }
        sources_.push_back(std::move(source));
    }
    return Result<void>::ok();
}

void MixedLoader::stop() {
    for (auto& source : sources_) {
        if (source.binpack) source.binpack->stop();
        if (source.mmdata) source.mmdata->stop();
    }
}

bool MixedLoader::next_batch(SparseBatch& out) {
    if (sources_.empty()) {
        error_ = "mixed loader is not started";
        return false;
    }
    const auto pull = [&](Source& source, SparseBatch& dst) -> bool {
        if (source.binpack) {
            if (source.binpack->next_batch(dst)) return true;
            error_ = source.binpack->error();
        } else {
            if (source.mmdata->next_batch(dst)) return true;
            error_ = source.mmdata->error();
        }
        return false;
    };
    if (sources_.size() == 1) return pull(sources_[0], out);

    out.clear();
    std::size_t total = 0;
    for (const auto& source : sources_) total += source.share;
    out.features.reserve(total);
    out.targets.reserve(total);
    SparseBatch part;
    for (auto& source : sources_) {
        if (!pull(source, part)) return false;
        out.features.insert(out.features.end(), std::make_move_iterator(part.features.begin()),
                            std::make_move_iterator(part.features.end()));
        out.targets.insert(out.targets.end(), part.targets.begin(), part.targets.end());
    }
    return true;
}

double MixedLoader::consumer_wait_seconds() const noexcept {
    double total = 0.0;
    for (const auto& source : sources_) {
        if (source.binpack) total += source.binpack->consumer_wait_seconds();
        if (source.mmdata) total += source.mmdata->consumer_wait_seconds();
    }
    return total;
}

bool MixedLoader::binpack_stats(BinpackLoader::Stats& out) const noexcept {
    bool any = false;
    out = BinpackLoader::Stats{};
    for (const auto& source : sources_) {
        if (!source.binpack) continue;
        const auto s = source.binpack->stats();
        out.blocks_decoded += s.blocks_decoded;
        out.positions_seen += s.positions_seen;
        out.kept += s.kept;
        out.dropped_no_score += s.dropped_no_score;
        out.dropped_in_check += s.dropped_in_check;
        out.dropped_capture_or_promotion += s.dropped_capture_or_promotion;
        out.dropped_max_score += s.dropped_max_score;
        out.seconds = std::max(out.seconds, s.seconds);
        any = true;
    }
    return any;
}

}  // namespace mm::trainer
