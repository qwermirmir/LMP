using Test

include(joinpath(@__DIR__, "..", "research", "compare_lmp_to_low_modes.jl"))

cfg = default_config()
@test cfg.config_ids == [401, 405]
@test cfg.kappa == 0.157
@test cfg.nev == 6
@test cfg.eig_tol == 1e-10
@test cfg.eigensolver == :inverse_subspace
@test cfg.oversample == 6
@test cfg.inverse_solve_tol == 1e-12
@test cfg.max_inverse_iters == 100
@test cfg.max_inverse_solve_iters == 20_000
@test cfg.cuda_visible_devices == "1"
@test occursin("16000epoch", cfg.checkpoint)
@test cfg.block_r == 4
@test !cfg.reuse_eigensystems
@test occursin("inverse subspace", settings_text(cfg))
@test occursin("absolute eig tol", settings_text(cfg))

single_cfg = parse_config(["--config-ids=405"])
@test single_cfg.config_ids == [405]
@test validate_config(single_cfg; require_files=false) === single_cfg

reuse_cfg = parse_config(["--reuse-eigensystems"])
@test reuse_cfg.reuse_eigensystems
@test occursin("reuse eigensystems   = true", settings_text(reuse_cfg))

metadata = Dict{String,Any}(
    "config_id" => 401,
    "gauge_sha256" => "gauge-sha",
    "checkpoint_sha256" => "checkpoint-sha",
    "operator" => "DdagD",
    "kappa" => 0.157,
    "nev" => 6,
)
@test validate_eigensystem_metadata(
    metadata, cfg, 401, "gauge-sha", "checkpoint-sha") === metadata
@test_throws ErrorException validate_eigensystem_metadata(
    metadata, cfg, 405, "gauge-sha", "checkpoint-sha")
