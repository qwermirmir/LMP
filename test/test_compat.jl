# Scripts written before the restructuring use the old submodule names.

using Test
using LMP

@testset "old submodule names" begin
    @test LMP.Layer_sequence._read_raw_gauge_to_gpu! === LMP._read_raw_gauge_to_gpu!
    @test LMP.Layer_sequence._make_gauge_staging === LMP._make_gauge_staging
    @test LMP.gpu.sync_W_to_gpu! === LMP.sync_W_to_gpu!
    @test LMP.activation.WF3x1 === LMP.WF3x1
    @test LMP.Layer_types.LossSumLayer === LMP.LossSumLayer
end

# Ported from the research branch (5845cb1): the configuration index counts
# from the start of training.
@testset "absolute training configuration index" begin
    @test LMP._training_config_index(0, 1, 1, 1, 320) == 1
    @test LMP._training_config_index(4000, 1, 1, 1, 320) == 161
    @test LMP._training_config_index(4000, 2, 1, 1, 320) == 162
    @test LMP._training_config_index(4000, 1, 2, 1, 320) == 1
    @test LMP._training_config_index(4000, 1, 2, 2, 320) == 2
end

@testset "loss curves use the steps in the training log" begin
    curve = LMP._training_loss_plot([0.8, 0.5, 0.3], 3, [4, 6], [0.9, 0.4])
    @test curve[1][:yaxis][:scale] == :log10
    @test curve[1][1][:x] == [4, 5, 6]
    @test curve[1][1][:y] == [0.8, 0.5, 0.3]
    @test curve[1][2][:x] == [4, 6]
    @test curve[1][2][:y] == [0.9, 0.4]

    train_only = LMP._training_loss_plot([0.8, 0.5], 0, Int[], Float64[])
    @test length(train_only.series_list) == 1
    @test train_only[1][1][:x] == [1, 2]
end

@testset "loss curves include nonpositive values" begin
    with_zero = LMP._training_loss_plot([0.1, 0.0], 0, Int[], Float64[])
    signed_test = LMP._training_loss_plot([0.1, 0.05], 0, [2], [-0.1])
    @test with_zero[1][:yaxis][:scale] == :identity
    @test signed_test[1][:yaxis][:scale] == :identity
end
