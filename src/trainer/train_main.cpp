// SPDX-License-Identifier: AGPL-3.0-or-later
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "board/attacks.h"
#include "nnue/architecture.h"
#include "platform/cpu_features.h"
#include "trainer/binpack_loader.h"
#include "trainer/data_loader.h"
#include "trainer/mixed_loader.h"
#include "trainer/model_cpu.h"
#include "util/config.h"

#if defined(MINIMICE_ENABLE_CUDA) && MINIMICE_ENABLE_CUDA
#include "trainer/model_cuda.h"
#endif

namespace {

int fail_critical(const std::string& reason) {
    std::cout << "info string CRITICAL ERROR train: " << reason << '\n';
    std::cout.flush();
    return 1;
}

float evaluate_validation_loss(const mm::trainer::CpuTrainer& cpu,
                               const std::vector<mm::data::PackedPosition>& val_pos,
                               float bt4_weight) {
    double sum = 0.0;
    for (const auto& pos : val_pos) {
        const auto feats = mm::data::decode_features(pos);
        const float score = cpu.forward_eval(feats, true);
        const float target = pos.blended_target(bt4_weight);
        const float max_z = score > 0.0f ? score : 0.0f;
        sum += static_cast<double>(max_z - score * target + std::log1p(std::exp(-std::abs(score))));
    }
    return static_cast<float>(sum / static_cast<double>(val_pos.size()));
}

// Splits a comma-separated path list, trimming surrounding spaces. An empty entry is an error
// (reported by the caller), never silently dropped.
bool split_path_list(const std::string& list, std::vector<std::string>& out) {
    out.clear();
    std::size_t start = 0;
    while (start <= list.size()) {
        const std::size_t comma = list.find(',', start);
        const std::size_t end = comma == std::string::npos ? list.size() : comma;
        std::string item = list.substr(start, end - start);
        const std::size_t first = item.find_first_not_of(" \t");
        const std::size_t last = item.find_last_not_of(" \t");
        if (first == std::string::npos) return false;
        out.push_back(item.substr(first, last - first + 1));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

// One training stage: its own step budget, LR schedule and data sources.
struct Stage {
    std::uint64_t steps = 0;
    std::uint64_t first_step = 0;  // global step at which the stage starts
    float lr = 0.0f;
    float lr_min = 0.0f;
    std::vector<mm::trainer::SourceSpec> sources;

    [[nodiscard]] std::uint64_t end_step() const noexcept { return first_step + steps; }
};

// Index of the stage that trains global step `step` (the next step to run); stages.size() when
// all stages are done.
std::size_t stage_of_step(const std::vector<Stage>& stages, std::uint64_t step) noexcept {
    for (std::size_t i = 0; i < stages.size(); ++i) {
        if (step < stages[i].end_step()) return i;
    }
    return stages.size();
}

// Checkpoint sidecar "<checkpoint>.stage": records the stage and the step within it.
mm::Result<void> write_stage_sidecar(const std::string& ckpt_path, std::size_t stage_index,
                                     std::uint64_t stage_step, std::uint64_t global_step) {
    const std::string path = ckpt_path + ".stage";
    std::ofstream out(path, std::ios::trunc);
    if (!out) return mm::Result<void>::fail("failed to write stage sidecar: " + path);
    out << "stage=" << (stage_index + 1) << "\nstage_step=" << stage_step
        << "\nglobal_step=" << global_step << '\n';
    out.flush();
    if (!out) return mm::Result<void>::fail("failed to write stage sidecar: " + path);
    return mm::Result<void>::ok();
}

// Reads the sidecar; found = false when it does not exist.
mm::Result<void> read_stage_sidecar(const std::string& ckpt_path, bool& found, std::uint64_t& stage,
                                    std::uint64_t& stage_step, std::uint64_t& global_step) {
    found = false;
    std::ifstream in(ckpt_path + ".stage");
    if (!in) return mm::Result<void>::ok();
    std::string line;
    bool have_stage = false;
    bool have_global = false;
    while (std::getline(in, line)) {
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::uint64_t value = std::strtoull(line.c_str() + eq + 1, nullptr, 10);
        if (key == "stage") {
            stage = value;
            have_stage = true;
        } else if (key == "stage_step") {
            stage_step = value;
        } else if (key == "global_step") {
            global_step = value;
            have_global = true;
        }
    }
    if (!have_stage || !have_global) {
        return mm::Result<void>::fail("malformed stage sidecar: " + ckpt_path + ".stage");
    }
    found = true;
    return mm::Result<void>::ok();
}


}  // namespace

int main(int argc, char** argv) {
    const mm::cpu::Features features = mm::cpu::detect();
    if (const char* missing = mm::cpu::missing_baseline_feature(features); missing != nullptr) {
        std::fputs("info string CRITICAL ERROR startup: CPU lacks ", stdout);
        std::fputs(missing, stdout);
        std::fputs("; MiniMice requires x86-64-v3 (AVX2)\n", stdout);
        return 1;
    }

    if (argc != 2) {
        return fail_critical("usage: minimice_train <config.cfg>");
    }

    mm::attacks::initialize();

    auto cfg_res = mm::util::Config::load_file(argv[1]);
    if (!cfg_res) return fail_critical(cfg_res.error());
    const auto& cfg_file = cfg_res.value();

    std::cout << "Architecture: kFtDim=" << mm::nnue::kFtDim
              << " kThreatInputs=" << mm::nnue::kThreatInputs << " kRouter=" << mm::nnue::kRouter
              << " kPawnPairs=" << mm::nnue::kPawnPairs << '\n';

    // Data source: "train_binpack" (comma-separated .binpack files, read directly) or the
    // converted .mmdata pair "train_data" / "val_data".
    // "train_sources" ("path:weight; path:weight; ...") mixes several sources in every batch and
    // takes precedence over both.
    auto train_binpack = cfg_file.optional_string("train_binpack", "");
    if (!train_binpack) return fail_critical(train_binpack.error());
    auto train_sources_text = cfg_file.optional_string("train_sources", "");
    if (!train_sources_text) return fail_critical(train_sources_text.error());
    const bool sources_mode = !train_sources_text.value().empty();
    const bool binpack_mode = !sources_mode && !train_binpack.value().empty();
    std::string train_data_path;
    std::string val_data_path;
    std::vector<mm::trainer::SourceSpec> run_sources;
    if (sources_mode) {
        if (!train_binpack.value().empty()) {
            std::cout << "warning: train_sources is set; train_binpack is ignored\n";
        }
        auto parsed = mm::trainer::parse_source_list(train_sources_text.value());
        if (!parsed) return fail_critical("train_sources: " + parsed.error());
        run_sources = std::move(parsed.value());
        auto val_data = cfg_file.optional_string("val_data", "");
        if (!val_data) return fail_critical(val_data.error());
        val_data_path = val_data.value();
    } else if (binpack_mode) {
        run_sources.push_back(mm::trainer::SourceSpec{train_binpack.value(), 1.0,
                                                      mm::trainer::SourceKind::Binpack});
    } else {
        auto train_data = cfg_file.require_string("train_data");
        auto val_data = cfg_file.require_string("val_data");
        if (!train_data) return fail_critical(train_data.error());
        if (!val_data) return fail_critical(val_data.error());
        train_data_path = train_data.value();
        val_data_path = val_data.value();
        run_sources.push_back(mm::trainer::SourceSpec{train_data_path, 1.0,
                                                      mm::trainer::SourceKind::Mmdata});
    }
    auto output_net = cfg_file.require_string("output_net");
    auto ckpt_dir = cfg_file.optional_string("checkpoint_dir", "");
    auto resume_ckpt = cfg_file.optional_string("resume_checkpoint", "");
    auto init_ckpt = cfg_file.optional_string("init_checkpoint", "");
    auto batch_size = cfg_file.optional_int("batch_size", 16384);
    auto shuffle_buf = cfg_file.optional_int("shuffle_buffer", 524288);
    auto total_steps = cfg_file.optional_int("steps", 10000);
    auto warmup_steps = cfg_file.optional_int("warmup_steps", 500);
    auto val_every = cfg_file.optional_int("val_every", 1000);
    auto ckpt_every = cfg_file.optional_int("ckpt_every", 2500);
    auto val_positions_max = cfg_file.optional_int("val_positions", 16384);
    auto lr = cfg_file.optional_double("lr", 1e-3);
    auto lr_min = cfg_file.optional_double("lr_min", 1e-5);
    auto wd = cfg_file.optional_double("weight_decay", 1e-4);
    auto bt4_weight = cfg_file.optional_double("bt4_weight", 0.75);
    auto seed = cfg_file.optional_int("seed", 1337);
    auto use_gpu = cfg_file.optional_bool("use_gpu", true);
    auto max_export_err = cfg_file.optional_double("export_max_err_cp", 12.0);
    auto mean_export_err = cfg_file.optional_double("export_mean_err_cp", 3.0);
    auto router_aux_weight = cfg_file.optional_double("router_aux_weight", 0.01);
    auto router_temp_start = cfg_file.optional_double("router_temp_start", 1.0);
    auto router_temp_end = cfg_file.optional_double("router_temp_end", 0.1);
    if (!router_aux_weight || !router_temp_start || !router_temp_end) {
        return fail_critical("invalid router parameter in trainer config");
    }

    if (!output_net) return fail_critical(output_net.error());
    if (!ckpt_dir) return fail_critical(ckpt_dir.error());
    if (!resume_ckpt) return fail_critical(resume_ckpt.error());
    if (!init_ckpt) return fail_critical(init_ckpt.error());
    if (!resume_ckpt.value().empty() && !init_ckpt.value().empty()) {
        return fail_critical(
            "init_checkpoint (warm start) and resume_checkpoint cannot both be set");
    }
    if (!batch_size || !shuffle_buf || !total_steps || !warmup_steps || !val_every || !ckpt_every ||
        !val_positions_max || !lr || !lr_min || !wd || !bt4_weight || !seed || !use_gpu ||
        !max_export_err || !mean_export_err) {
        return fail_critical("invalid numeric/boolean parameter in trainer config");
    }

    mm::trainer::TrainerConfig tcfg;
    tcfg.lr = static_cast<float>(lr.value());
    tcfg.lr_min = static_cast<float>(lr_min.value());
    tcfg.warmup_steps = static_cast<std::uint64_t>(warmup_steps.value());
    tcfg.total_steps = static_cast<std::uint64_t>(total_steps.value());
    tcfg.weight_decay = static_cast<float>(wd.value());
    tcfg.bt4_weight = static_cast<float>(bt4_weight.value());
    tcfg.batch_size = static_cast<std::size_t>(batch_size.value());
    tcfg.seed = static_cast<std::uint64_t>(seed.value());
    tcfg.router_aux_weight = static_cast<float>(router_aux_weight.value());
    tcfg.router_temp_start = static_cast<float>(router_temp_start.value());
    tcfg.router_temp_end = static_cast<float>(router_temp_end.value());

    // Stages: stage1_steps .. stage4_steps (contiguous), each with its own LR range and sources.
    constexpr int kMaxStages = 4;
    std::vector<Stage> stages;
    for (int k = 1; k <= kMaxStages; ++k) {
        const std::string prefix = "stage" + std::to_string(k) + "_";
        if (!cfg_file.has(prefix + "steps")) {
            for (int later = k + 1; later <= kMaxStages; ++later) {
                const std::string lp = "stage" + std::to_string(later) + "_";
                if (cfg_file.has(lp + "steps") || cfg_file.has(lp + "lr") ||
                    cfg_file.has(lp + "lr_min") || cfg_file.has(lp + "sources")) {
                    return fail_critical("stage" + std::to_string(later) +
                                         " is configured but " + prefix + "steps is missing");
                }
            }
            if (cfg_file.has(prefix + "lr") || cfg_file.has(prefix + "lr_min") ||
                cfg_file.has(prefix + "sources")) {
                return fail_critical(prefix + "steps is required when the stage is configured");
            }
            break;
        }
        auto st_steps = cfg_file.optional_int(prefix + "steps", 0);
        auto st_lr = cfg_file.optional_double(prefix + "lr", lr.value());
        auto st_lr_min = cfg_file.optional_double(prefix + "lr_min", lr_min.value());
        auto st_sources = cfg_file.optional_string(prefix + "sources", "");
        if (!st_steps || !st_lr || !st_lr_min || !st_sources) {
            return fail_critical("invalid " + prefix + "* parameter in trainer config");
        }
        if (st_steps.value() <= 0) return fail_critical(prefix + "steps must be > 0");
        Stage stage;
        stage.steps = static_cast<std::uint64_t>(st_steps.value());
        stage.lr = static_cast<float>(st_lr.value());
        stage.lr_min = static_cast<float>(st_lr_min.value());
        if (st_sources.value().empty()) {
            stage.sources = run_sources;
        } else {
            auto parsed = mm::trainer::parse_source_list(st_sources.value());
            if (!parsed) return fail_critical(prefix + "sources: " + parsed.error());
            stage.sources = std::move(parsed.value());
        }
        stages.push_back(std::move(stage));
    }
    const bool staged = !stages.empty();
    if (staged) {
        if (cfg_file.has("steps")) {
            std::cout << "warning: stage1_steps.. are set; the steps key is ignored\n";
        }
        std::uint64_t first = 0;
        for (auto& stage : stages) {
            stage.first_step = first;
            first += stage.steps;
        }
        tcfg.total_steps = first;
    } else {
        Stage only;
        only.steps = tcfg.total_steps;
        only.first_step = 0;
        only.lr = tcfg.lr;
        only.lr_min = tcfg.lr_min;
        only.sources = run_sources;
        stages.push_back(std::move(only));
    }

    bool any_binpack = false;
    for (const auto& stage : stages) {
        for (const auto& source : stage.sources) {
            if (source.kind == mm::trainer::SourceKind::Binpack) any_binpack = true;
        }
    }

    mm::trainer::BinpackLoader::Options bopts;
    std::string validation_file_path;
    if (any_binpack) {
        // Measured: the batch assembler, not decoding, limits the loader at about 4.6M
        // positions/s, so three decode threads saturate it.
        auto loader_threads = cfg_file.optional_int("loader_threads", 3);
        auto score_weight = cfg_file.optional_double("score_weight", bt4_weight.value());
        auto score_is_q = cfg_file.optional_bool("score_is_q", true);
        auto cp_scale = cfg_file.optional_double("cp_scale", 400.0);
        auto drop_no_score = cfg_file.optional_bool("drop_no_score", true);
        auto drop_in_check = cfg_file.optional_bool("drop_in_check", true);
        auto drop_noisy = cfg_file.optional_bool("drop_capture_or_promotion", true);
        auto max_abs_score = cfg_file.optional_int("max_abs_score", 0);
        // Required for the plain train_binpack mode; with train_sources it is optional when
        // val_data supplies the validation positions.
        auto validation_file = binpack_mode ? cfg_file.require_string("validation_file")
                                            : cfg_file.optional_string("validation_file", "");
        auto validation_blocks = cfg_file.optional_int("validation_blocks", 64);
        if (!validation_file) return fail_critical(validation_file.error());
        if (!loader_threads || !score_weight || !score_is_q || !cp_scale || !drop_no_score ||
            !drop_in_check || !drop_noisy || !max_abs_score || !validation_blocks) {
            return fail_critical("invalid binpack loader parameter in trainer config");
        }
        if (loader_threads.value() < 1) return fail_critical("loader_threads must be >= 1");
        if (validation_blocks.value() < 1) return fail_critical("validation_blocks must be >= 1");
        if (binpack_mode) {
            std::vector<std::string> checked;
            if (!split_path_list(train_binpack.value(), checked)) {
                return fail_critical("train_binpack has an empty entry: '" +
                                     train_binpack.value() + "'");
            }
        }
        if (validation_file.value().empty() && val_data_path.empty()) {
            return fail_critical("train_sources needs validation_file or val_data");
        }
        validation_file_path = validation_file.value();
        bopts.threads = static_cast<std::size_t>(loader_threads.value());
        bopts.score_weight = static_cast<float>(score_weight.value());
        bopts.score_is_q = score_is_q.value();
        bopts.cp_scale = cp_scale.value();
        bopts.drop_no_score = drop_no_score.value();
        bopts.drop_in_check = drop_in_check.value();
        bopts.drop_capture_or_promotion = drop_noisy.value();
        bopts.max_abs_score = static_cast<int>(max_abs_score.value());
        bopts.validation_file = validation_file.value();
        bopts.validation_blocks =
            validation_file.value().empty() ? 0
                                            : static_cast<std::size_t>(validation_blocks.value());
        bopts.batch_size = tcfg.batch_size;
        bopts.shuffle_capacity = static_cast<std::size_t>(shuffle_buf.value());
        bopts.cycle = true;
        // The validation loss blends with the same weight as the training targets.
        if (!validation_file_path.empty()) tcfg.bt4_weight = bopts.score_weight;
    } else if (val_data_path.empty()) {
        return fail_critical("train_sources needs val_data");
    }

    mm::Result<std::vector<mm::data::PackedPosition>> val_pos_res =
        mm::Result<std::vector<mm::data::PackedPosition>>::fail("no validation data");
    if (!validation_file_path.empty()) {
        // The validation blocks are the tail of this one file.
        mm::trainer::BinpackLoader::Options vopts = bopts;
        vopts.paths = {validation_file_path};
        val_pos_res = mm::trainer::BinpackLoader::load_validation(
            vopts, static_cast<std::size_t>(val_positions_max.value()));
    } else {
        val_pos_res = mm::trainer::load_packed_dataset(
            val_data_path, static_cast<std::size_t>(val_positions_max.value()));
    }
    if (!val_pos_res) return fail_critical(val_pos_res.error());
    const auto& val_positions = val_pos_res.value();

    // Heap-allocated: parameters plus AdamW moments exceed the 1 MiB default stack on Windows.
    const auto cpu_trainer_storage = std::make_unique<mm::trainer::CpuTrainer>();
    mm::trainer::CpuTrainer& cpu_trainer = *cpu_trainer_storage;
    if (!resume_ckpt.value().empty()) {
        if (auto r = cpu_trainer.load_checkpoint(resume_ckpt.value()); !r) {
            return fail_critical(r.error());
        }
        std::cout << "Resumed checkpoint " << resume_ckpt.value() << " at step "
                  << cpu_trainer.step() << '\n';
    } else {
        // Fresh state: step 0, zero AdamW moments, configured LR schedule.
        cpu_trainer.initialize(tcfg.seed);
        if (!init_ckpt.value().empty()) {
            // Warm start: weights only; optimizer state, step and schedule are not taken.
            const auto warm_storage = std::make_unique<mm::trainer::CpuTrainer>();
            if (auto r = warm_storage->load_checkpoint(init_ckpt.value()); !r) {
                return fail_critical(r.error());
            }
            cpu_trainer.params() = warm_storage->params();
            std::cout << "Warm start: weights from " << init_ckpt.value() << " (checkpoint step "
                      << warm_storage->step() << "); training starts at step 0\n";
        }
    }

    if (!ckpt_dir.value().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(ckpt_dir.value(), ec);
        if (ec) return fail_critical("failed creating checkpoint_dir: " + ec.message());
    }

    // Resuming a staged run: the checkpoint's stage sidecar must agree with the stage the config
    // places that step in (the stage of the last completed step).
    if (staged && !resume_ckpt.value().empty() && cpu_trainer.step() > 0) {
        bool found = false;
        std::uint64_t side_stage = 0;
        std::uint64_t side_stage_step = 0;
        std::uint64_t side_global = 0;
        if (auto r = read_stage_sidecar(resume_ckpt.value(), found, side_stage, side_stage_step,
                                        side_global);
            !r) {
            return fail_critical(r.error());
        }
        const std::size_t last_done = stage_of_step(stages, cpu_trainer.step() - 1);
        if (found) {
            if (side_global != cpu_trainer.step() || last_done >= stages.size() ||
                side_stage != last_done + 1) {
                return fail_critical("resume checkpoint stage record (stage " +
                                     std::to_string(side_stage) + ", global step " +
                                     std::to_string(side_global) +
                                     ") does not match the stage configuration at step " +
                                     std::to_string(cpu_trainer.step()));
            }
        } else {
            std::cout << "note: no stage sidecar next to the resume checkpoint; stage derived "
                         "from the step count\n";
        }
    }

    mm::trainer::MixedLoader loader;
    std::size_t loaded_stage = stages.size();
    const auto start_stage_loader = [&](std::size_t stage_index) -> mm::Result<void> {
        mm::trainer::MixedLoader::Options mopts;
        mopts.sources = stages[stage_index].sources;
        mopts.batch_size = tcfg.batch_size;
        mopts.shuffle_capacity = static_cast<std::size_t>(shuffle_buf.value());
        mopts.seed = tcfg.seed ^ (cpu_trainer.step() * 0x9e3779b97f4a7c15ULL);
        mopts.cycle = true;
        mopts.binpack = bopts;
        mopts.mmdata_weight = static_cast<float>(bt4_weight.value());
        mopts.strict_validation_file = binpack_mode;
        loaded_stage = stage_index;
        return loader.start(mopts);
    };
    const std::size_t first_stage = stage_of_step(stages, cpu_trainer.step());
    std::string dataset_description = "none (training already complete)";
    if (first_stage < stages.size()) {
        if (auto r = start_stage_loader(first_stage); !r) return fail_critical(r.error());
        dataset_description = loader.description();
    }
    const auto next_batch = [&](mm::trainer::SparseBatch& out) { return loader.next_batch(out); };
    const auto loader_error = [&]() -> std::string { return loader.error(); };
    const auto loader_wait_seconds = [&]() { return loader.consumer_wait_seconds(); };

#if defined(MINIMICE_ENABLE_CUDA) && MINIMICE_ENABLE_CUDA
    mm::trainer::CudaTrainer gpu_trainer;
    if (use_gpu.value()) {
        // The config carries the router settings (temperature schedule over total_steps).
        if (auto r = gpu_trainer.initialize(tcfg.batch_size, &tcfg); !r) {
            return fail_critical(r.error());
        }
        if (auto r = gpu_trainer.upload_from_cpu(cpu_trainer); !r) return fail_critical(r.error());
        std::cout << "Training on CUDA GPU | batch=" << tcfg.batch_size
                  << " | dataset=" << dataset_description << '\n';
    } else {
        std::cout << "Training on CPU reference path | batch=" << tcfg.batch_size
                  << " | dataset=" << dataset_description << '\n';
    }
#else
    if (use_gpu.value()) {
        return fail_critical("use_gpu=true requested, but binary was built without CUDA support");
    }
    std::cout << "Training on CPU reference path | batch=" << tcfg.batch_size
              << " | dataset=" << dataset_description << '\n';
#endif

    mm::trainer::SparseBatch batch;
    const auto cpu_grads_storage = std::make_unique<mm::trainer::TrainerGrads>();
    mm::trainer::TrainerGrads& cpu_grads = *cpu_grads_storage;
    const auto t_start = std::chrono::steady_clock::now();
    std::uint64_t positions_processed = 0;

    for (std::size_t stage_index = 0; stage_index < stages.size(); ++stage_index) {
    const Stage& stage = stages[stage_index];
    if (cpu_trainer.step() >= stage.end_step()) continue;  // finished before this resume
    if (loaded_stage != stage_index) {
        loader.stop();
        if (auto r = start_stage_loader(stage_index); !r) return fail_critical(r.error());
    }
    // LR schedule of this stage: warm-up only in stage 1, then cosine decay over the stage.
    mm::trainer::TrainerConfig stage_cfg = tcfg;
    stage_cfg.lr = stage.lr;
    stage_cfg.lr_min = stage.lr_min;
    stage_cfg.total_steps = stage.steps;
    stage_cfg.warmup_steps = stage_index == 0 ? tcfg.warmup_steps : 0;
    if (staged) {
        std::cout << "Stage " << (stage_index + 1) << "/" << stages.size() << ": steps "
                  << stage.first_step << ".." << stage.end_step() << " | lr=" << stage.lr << "->"
                  << stage.lr_min << " | dataset=" << loader.description() << '\n';
        std::cout.flush();
    }

    while (cpu_trainer.step() < stage.end_step()) {
        if (!next_batch(batch)) {
            return fail_critical("data loader stopped unexpectedly: " + loader_error());
        }
        const std::uint64_t cur_step = cpu_trainer.step();
        const float step_lr =
            mm::trainer::CpuTrainer::schedule_lr(cur_step - stage.first_step, stage_cfg);

        float loss = 0.0f;
#if defined(MINIMICE_ENABLE_CUDA) && MINIMICE_ENABLE_CUDA
        if (use_gpu.value()) {
            auto lres = gpu_trainer.forward_backward(batch, true, cur_step);
            if (!lres) return fail_critical(lres.error());
            loss = lres.value();
            if (auto r = gpu_trainer.adamw_step(step_lr, tcfg); !r) return fail_critical(r.error());
            cpu_trainer.set_step(cur_step + 1);
        } else
#endif
        {
            loss = cpu_trainer.forward_backward(batch, cpu_grads, true,
                                                mm::trainer::CpuTrainer::router_opts(cur_step, tcfg));
            cpu_trainer.adamw_step(cpu_grads, step_lr, tcfg);
        }

        positions_processed += batch.size();
        const std::uint64_t done_step = cpu_trainer.step();

        if (done_step % 100 == 0 || done_step == stage.end_step()) {
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            const double rate = static_cast<double>(positions_processed) / std::max(elapsed, 1e-6);
            const double idle_pct = 100.0 * loader_wait_seconds() / std::max(elapsed, 1e-6);
            std::cout << "step " << done_step << "/" << tcfg.total_steps << " | lr=" << step_lr
                      << " | loss=" << loss << " | rate=" << static_cast<std::uint64_t>(rate)
                      << " pos/s | loader_wait=" << idle_pct << "%\n";
            std::cout.flush();
        }

        if (val_every.value() > 0 &&
            (done_step % static_cast<std::uint64_t>(val_every.value()) == 0 ||
             done_step == stage.end_step())) {
#if defined(MINIMICE_ENABLE_CUDA) && MINIMICE_ENABLE_CUDA
            if (use_gpu.value()) {
                if (auto r = gpu_trainer.download_to_cpu(cpu_trainer); !r) {
                    return fail_critical(r.error());
                }
            }
#endif
            const float vloss = evaluate_validation_loss(cpu_trainer, val_positions, tcfg.bt4_weight);
            std::cout << "validation step " << done_step << " | val_loss=" << vloss << " ("
                      << val_positions.size() << " positions)\n";
            std::cout.flush();
        }

        if (!ckpt_dir.value().empty() && ckpt_every.value() > 0 &&
            (done_step % static_cast<std::uint64_t>(ckpt_every.value()) == 0 ||
             done_step == stage.end_step())) {
#if defined(MINIMICE_ENABLE_CUDA) && MINIMICE_ENABLE_CUDA
            if (use_gpu.value()) {
                if (auto r = gpu_trainer.download_to_cpu(cpu_trainer); !r) {
                    return fail_critical(r.error());
                }
            }
#endif
            const std::string ckpt_path =
                ckpt_dir.value() + "/step_" + std::to_string(done_step) + ".mmckpt";
            if (auto r = cpu_trainer.save_checkpoint(ckpt_path); !r) {
                return fail_critical(r.error());
            }
            if (staged) {
                if (auto r = write_stage_sidecar(ckpt_path, stage_index,
                                                 done_step - stage.first_step, done_step);
                    !r) {
                    return fail_critical(r.error());
                }
            }
            std::cout << "Saved checkpoint: " << ckpt_path << '\n';
        }
    }

    loader.stop();
    if (mm::trainer::BinpackLoader::Stats s; loader.binpack_stats(s)) {
        std::cout << "Binpack loader: seen=" << s.positions_seen << " kept=" << s.kept
                  << " no_score=" << s.dropped_no_score << " in_check=" << s.dropped_in_check
                  << " capture_or_promotion=" << s.dropped_capture_or_promotion
                  << " max_score=" << s.dropped_max_score << " | "
                  << static_cast<std::uint64_t>(s.positions_per_second()) << " decoded pos/s\n";
    }
    }  // stages

#if defined(MINIMICE_ENABLE_CUDA) && MINIMICE_ENABLE_CUDA
    if (use_gpu.value()) {
        if (auto r = gpu_trainer.download_to_cpu(cpu_trainer); !r) return fail_critical(r.error());
    }
#endif

    const std::size_t export_check_count = std::min<std::size_t>(val_positions.size(), 1024);
    std::vector<mm::data::PackedPosition> check_set(
        val_positions.begin(),
        val_positions.begin() + static_cast<std::ptrdiff_t>(export_check_count));

    auto exp = cpu_trainer.export_and_verify(output_net.value(), check_set,
                                             static_cast<float>(max_export_err.value()),
                                             static_cast<float>(mean_export_err.value()));
    if (!exp) return fail_critical(exp.error());

    std::cout << "Export verified: " << output_net.value() << " | checked="
              << exp.value().checked_positions
              << " | mean_abs_err=" << exp.value().mean_abs_err_cp
              << " cp | max_abs_err=" << exp.value().max_abs_err_cp << " cp";
    if constexpr (mm::nnue::kRouter) std::cout << " | router_flips=" << exp.value().router_flips;
    std::cout << '\n';
    return 0;
}
