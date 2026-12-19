// PROJECT LUMEN AI — core/include/lumen/serialize.h
// Binary checkpoint format.
//
// Layout (little-endian, native float32):
//   magic  "LUMN"         4 bytes
//   version u32           currently 2
//   config                7 x i32, 1 x f32, 1 x u8  (see write_config)
//   training state        i32 step, i64 tokens_seen, u64 rng_state,
//                         f64 best_val, u32 note_len, note bytes
//   parameter blob        u32 count, then per tensor:
//                           u32 name_len, name, u32 rank, rank x i32 dims,
//                           numel x f32
//   optimizer blob        u8 has_optimizer, [u64 step_count, m blob, v blob]
//
// Parameter tensors are written by *name*, so the loader verifies the
// architecture matches the file instead of silently mis-binding weights —
// the failure mode that makes hand-rolled checkpoint formats dangerous.
#pragma once

#include <memory>
#include <string>

#include "lumen/dataset.h"
#include "lumen/layers.h"
#include "lumen/optim.h"

namespace lumen {

struct TrainState {
  int step = 0;
  i64 tokens_seen = 0;
  u64 rng_state = 0;
  double best_val_loss = 1e9;
  std::string note;
};

void save_checkpoint(const std::string& path, LumenLiteModel& model, const Adam* optimizer,
                     const TrainState& state);
std::unique_ptr<LumenLiteModel> load_checkpoint(const std::string& path, LumenLiteConfig* cfg_out,
                                                TrainState* state_out, Adam* optimizer_out);

// Cheap integrity check used by tests and by the model manager UI.
struct CheckpointInfo {
  LumenLiteConfig cfg;
  TrainState state;
  i64 num_params = 0;
  bool has_optimizer = false;
};
CheckpointInfo inspect_checkpoint(const std::string& path);

}  // namespace lumen
