# Latency Reduction (Overhead SAM 3.1 + Gemini Background Memory DB)

Speeds up robot runs by combining:
1. **Hosted SAM 3.1 (Meta Model API)** on the fixed overhead camera to locate the target object and detect exact pixel shifts.
2. **SQLite Memory DB (`node:sqlite`, `.agent-memory/memory.db`)** storing overhead pixel → robot `(X, Y)` mm calibration, verified rig facts, past episodes + keyframes, and playbooks.
3. **Fast Background Gemini model (`thinking_level: low`)** that confirms scene changes (`no_change` / `partial_change` / `major_change`) before Turn 1 and distills lessons asynchronously after each run finishes.
4. **Main Gemini model** that receives the Memory Brief as an optional starting prior (can adopt, adapt, or ignore it) with adaptive reasoning effort (`low` / `medium` / `high`) and automatic escalation to `high` on any failure.

## Setup

Add your Meta Model API key to `.env` alongside `GEMINI_API_KEY`:

```sh
MODEL_API_KEY=your_meta_model_api_key
GEMINI_API_KEY=your_gemini_api_key
```

## Commands

Run from the repo root:

```sh
# 1. Seed initial rig facts & baseline (9m14s / 21 turns) from run 6632165c
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts seed --overhead overhead

# 2. Quick one-shot SAM 3.1 check on the overhead camera
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts sam "wooden block" --overhead overhead

# 3. 4-point auto-calibration (maps overhead SAM 3.1 pixels -> robot X/Y mm)
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts calibrate --overhead overhead

# 4. Run WITH Memory DB + SAM 3.1 (auto classifies no_change / partial_change / major_change)
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts run "pickup the block that you see" \
  --overhead overhead --extra-cameras wrist

# 5. Run baseline WITHOUT memory for A/B latency comparison
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts run "pickup the block that you see" \
  --overhead overhead --extra-cameras wrist --memory off

# 6. Compare latencies side-by-side & inspect Memory DB
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts compare
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts memory show
```
