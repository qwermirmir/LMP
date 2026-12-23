#!/usr/bin/env julia

ENV["CUDA_VISIBLE_DEVICES"] = get(ENV, "CUDA_VISIBLE_DEVICES", "1")

using LinearAlgebra
using Printf
using CUDA
using LatticeDiracOperators

include(joinpath(@__DIR__, "compare_lmp_to_low_modes.jl"))

function field_difference_norm(a, b)
    tmp = similar(a)
    copy_field!(tmp, a)
    axpby!(-1, b, 1, tmp)
    return field_norm(tmp)
end

function phase_aligned_difference(exact, candidate)
    overlap = inner_product(exact, candidate)
    phase = abs(overlap) > 0 ? conj(overlap) / abs(overlap) : one(ComplexF64)
    aligned = similar(candidate)
    axpby!(phase, candidate, 0, aligned)
    return field_difference_norm(exact, aligned), overlap
end

function rayleigh_quotient(problem, vector)
    Dv = similar(vector)
    mul!(Dv, problem.D, vector)
    return real(inner_product(Dv, Dv) / inner_product(vector, vector))
end

function to_gpu_fields(problem, cpu_fields)
    gpu_fields = [similar(problem.x) for _ in cpu_fields]
    for i in eachindex(cpu_fields)
        LatticeDiracOperators.substitute_fermion!(gpu_fields[i], cpu_fields[i])
        normalize_field!(gpu_fields[i])
    end
    return gpu_fields
end

function ritz_vectors(problem, cfg)
    layers = build_lmp_32pt_layers(
        problem.U, problem.x, problem.D;
        max_len=cfg.max_len,
        num_eig=cfg.nev,
        block_r=cfg.block_r,
        init_gpu=false,
    )
    load_checkpoint!(cfg.checkpoint, layers, Adam())
    refresh_model!(layers, problem.D, problem.U)

    raw = layers[1:end-1]([problem.U])
    layers[end](raw)
    CUDA.synchronize()

    coefficients = copy(layers[end]._evecs)
    values = copy(layers[end]._evals)
    rotated = [similar(problem.x) for _ in 1:cfg.nev]
    for k in 1:cfg.nev
        combine!(rotated[k], raw, view(coefficients, :, k), cfg.nev)
        normalize_field!(rotated[k])
    end
    return raw, rotated, values
end

function diagnose_configuration(cfg, id, checkpoint_sha)
    println("\nconfiguration = cfg$id")
    problem = load_raw_problem(cfg, id)
    stored = load_validated_eigensystem(cfg, id, checkpoint_sha)
    exact = to_gpu_fields(problem, stored.vectors)
    raw, rotated, ritz_values = ritz_vectors(problem, cfg)

    println("mode  exact_lambda       ritz_lambda        direct_RQ          " *
            "raw_diff    ritz_diff   phase_diff  abs_overlap")
    for k in 1:cfg.nev
        raw_diff = field_difference_norm(exact[k], raw[k])
        ritz_diff = field_difference_norm(exact[k], rotated[k])
        phase_diff, overlap = phase_aligned_difference(exact[k], rotated[k])
        direct_rq = rayleigh_quotient(problem, rotated[k])
        @printf(
            "%4d  %.10e  %.10e  %.10e  %.6f  %.6f  %.6f  %.8f\n",
            k, stored.values[k], ritz_values[k], direct_rq,
            raw_diff, ritz_diff, phase_diff, abs(overlap),
        )
    end
    flush(stdout)
end

function main()
    cfg = default_config()
    cfg.reuse_eigensystems = true
    validate_config(cfg)

    println("LMP individual-vector definition diagnostic")
    println("  physical GPU       = ", cfg.cuda_visible_devices)
    println("  configurations     = ", join(cfg.config_ids, ", "))
    println("  operator            = D' * D")
    println("  Wilson kappa        = ", cfg.kappa)
    println("  exact modes         = ", cfg.nev)
    println("  checkpoint          = ", cfg.checkpoint)
    println("  comparison          = normalized exact vs raw and Ritz-rotated LMP")
    println("  phase_diff          = min_theta ||v - exp(i theta) p||")
    flush(stdout)

    checkpoint_sha = file_sha256(cfg.checkpoint)
    for id in cfg.config_ids
        diagnose_configuration(cfg, id, checkpoint_sha)
    end
end

main()
