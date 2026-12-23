# Long-only 33-path LMP Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Start a verified 4,000-step, 24-vector LMP training run with one identity path and straight paths of lengths 2, 4, 6, and 8 in all eight signed directions.

**Architecture:** Extend only the existing path factory with a new symbol; preserve the old long and short variants. Reuse the established `train_lmp.jl` trainer through a launcher with isolated output paths and the short experiment's initialization seed. Run an exact path/checkpoint test and two-step smoke before starting the full run.

**Tech Stack:** Julia 1.11, LMP, JLD2, CUDA, existing raw gauge ensemble.

## Global Constraints

- Keep 33 path slots, 32 PT layers, 24 output vectors, BlockScalar `r=2`, `κ=0.158`, batch 1, Adam learning rate 0.001, and 4,000 optimizer steps.
- Keep the existing 320 training and 20 test configurations, Ritz-only objective, `INIT_SEED=20260918`, and configuration-selection seed 42.
- Never overwrite, interrupt, or replace an intentional running experiment. New smoke and full outputs must have separate, unique paths.
- Do not change DDalphaAMG, the existing `:long` or `:short_repeat4` behavior, or solver comparison settings.

---

### Task 1: Exact long-only path variant

**Files:**
- Modify: `src/LMP.jl:135`
- Create: `test/long_only2468_paths.jl`

**Interfaces:**
- Consumes: `LMP._default_lmp_paths(max_len; path_variant)` and `LMP.build_lmp_32pt_layers(U, x, D; path_variant)`.
- Produces: `path_variant=:long_only2468`, returning 33 `Paths` in identity-first, length-major order.

- [ ] **Step 1: Write the failing test** in `test/long_only2468_paths.jl`:

```julia
using Test, LMP, Gaugefields, JLD2

@testset "long-only 2468 paths" begin
    expected = vcat([[0]], [fill(d, len) for len in (2, 4, 6, 8)
                                        for d in (1, 2, 3, 4, -1, -2, -3, -4)])
    paths = LMP._default_lmp_paths(8; path_variant=:long_only2468)
    @test length(paths) == 33
    @test [p[1] for p in paths] == expected
    @test length(unique(expected)) == 33
    @test [p[1] for p in LMP._default_lmp_paths(5; path_variant=:long)][1] == [0]
    @test length(LMP._default_lmp_paths(1; path_variant=:short_repeat4)) == 33

    U = Initialize_Gaugefields(3, 0, 4, 4, 4, 4; condition="cold")
    layer = PTLayer(paths, U, 33)
    short_layer = PTLayer(LMP._default_lmp_paths(1; path_variant=:short_repeat4), U, 33)
    @test length(layer.W) == length(short_layer.W) == 1089
    mktempdir() do dir
        file = joinpath(dir, "long_only.jld2")
        opt = Adam()
        save_checkpoint(file, [layer], opt)
        @test JLD2.load(file, "layer_1_paths") == [[p[1]] for p in paths]
        @test_throws ArgumentError load_checkpoint!(file, [short_layer], opt)
    end
end
```

- [ ] **Step 2: Verify RED.** Run `julia --project=. --startup-file=no test/long_only2468_paths.jl` from the package root. Expect failure because `:long_only2468` is unknown.
- [ ] **Step 3: Implement** the following branch before the existing `:short_repeat4` branch in `src/LMP.jl`:

```julia
if path_variant == :long_only2468
    P = Paths[Paths([[0]])]
    for len in (2, 4, 6, 8), d in (1, 2, 3, 4, -1, -2, -3, -4)
        push!(P, Paths([fill(d, len)]))
    end
    return P
end
```

- [ ] **Step 4: Verify GREEN.** Run `julia --project=. --startup-file=no test/long_only2468_paths.jl` and `julia --project=. --startup-file=no test/short33_paths.jl`; both must pass.
- [ ] **Step 5: Commit** only `src/LMP.jl` and `test/long_only2468_paths.jl` after checking the pre-existing diff in `src/LMP.jl`; do not stage unrelated user edits. If clean isolation is not possible, leave the implementation uncommitted and report why.

### Task 2: Reuse the trainer and validate smoke

**Files:**
- Create: `scripts/training/run_train_lmp_longonly2468_k158_24eig_r2_4000_20260922.jl`

**Interfaces:**
- Consumes: the `:long_only2468` variant from Task 1 and `scripts/training/train_lmp.jl`.
- Produces: separate smoke and full checkpoint directories under `/data1/choi/`.

- [ ] **Step 1: Copy the known-good short launcher** and change only the smoke flag name, output directories, path variant, checkpoint prefix/suffix, and smoke pass label. Keep all other environment settings byte-for-byte equivalent. Use `LONGONLY2468_SMOKE`, smoke directory `/data1/choi/LMP_longonly2468_k158_24eig_r2_smoke_20260922`, full directory `/data1/choi/LMP_longonly2468_k158_24eig_r2_4000_20260922`, variant `long_only2468`, prefix `(16x32)32PTlayer33longonlypath(kappa=0.158)`, and suffix `(longonly2468)(maxlen8)(xavier_init)(24eig)(320config)(blockscalar_r=2)(adamfix)`.
- [ ] **Step 2: Verify the launcher parses** using `julia --project=LMP --startup-file=no -e 'Meta.parseall(read("scripts/training/run_train_lmp_longonly2468_k158_24eig_r2_4000_20260922.jl", String)); println("PARSE_OK")'` from the workspace root. Expect `PARSE_OK`.
- [ ] **Step 3: Run two-step smoke** on GPU 0, after confirming enough free memory, via `LONGONLY2468_SMOKE=true CUDA_VISIBLE_DEVICES=0 julia --project=LMP --startup-file=no scripts/training/run_train_lmp_longonly2468_k158_24eig_r2_4000_20260922.jl`. Expect `LONGONLY2468_SMOKE_PASS`, optimizer step 2, finite weights, changed weights, and loss round-trip equality. Verify the checkpoint PT paths and output location. If GPU 0 is too busy or lacks memory, report the condition and wait rather than changing devices without direction.
- [ ] **Step 4: Commit** the launcher alone, leaving unrelated files untouched.

### Task 3: Start the full training run

**Files:**
- Create at runtime: `/data1/choi/LMP_longonly2468_k158_24eig_r2_4000_20260922/`

**Interfaces:**
- Consumes: verified launcher and an available GPU with sufficient free memory.
- Produces: live training log, checkpoints at 0/1000/2000/3000/4000, and final checkpoint after completion.

- [ ] **Step 1: Check resources and exact targets** with `nvidia-smi`, `ps -eo pid,etime,cmd`, and `test ! -e /data1/choi/LMP_longonly2468_k158_24eig_r2_4000_20260922`. Do not stop another run or reuse an existing directory.
- [ ] **Step 2: Start** `CUDA_VISIBLE_DEVICES=0 julia --project=LMP --startup-file=no scripts/training/run_train_lmp_longonly2468_k158_24eig_r2_4000_20260922.jl` in a persistent session with stdout/stderr sent to a new run log only when GPU 0 has enough free memory and compute availability. Do not alter experiment settings to make it fit or interrupt another process.
- [ ] **Step 3: Verify launch** by checking the process is alive, the log reports `path_variant=long_only2468`, 33 paths, 24 vectors, `r=2`, `κ=0.158`, step 1, and initial checkpoint. Report the session, log/checkpoint paths, GPU, and current step to the user. Do not claim training has finished merely because it started.
