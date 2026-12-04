// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include "platform/cpu_features.h"

namespace mm {

// Runs the engine after baseline CPU feature verification has succeeded.
int run_engine(int argc, char** argv, const cpu::Features& features);

}  // namespace mm
