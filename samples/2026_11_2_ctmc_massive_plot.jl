import Pkg
Pkg.activate(".")

using Revise
using JuliaProp
using Plots
using LinearAlgebra
using HDF5
using Printf
using FFTW
using DSP
using Statistics

# sampling
using Random
const IP     = 0.5
const ZZ     = 1.0
const A      = sqrt(2*IP)
const LAMBDA = 2 * (2*IP)^(3/2) / 3        # = 2/3

# sampling
# 对数域构造 t 的 CDF(自动规避端点 NaN)
function build_t_cdf(E, lb, rb; n = 20_000)
    ts   = collect(range(lb, rb; length = n))
    logw = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        F = abs(E(ts[i]))
        logw[i] = (F ≤ 0 || !isfinite(F)) ? -Inf : -1.5*log(F) - LAMBDA/F
    end
    m = maximum(logw)
    isfinite(m) || error("整个区间 E(t) ≈ 0,权重处处为 0")
    ws  = exp.(logw .- m)                  # ← 安全归一化
    cdf = cumsum(ws); cdf ./= cdf[end]
    return ts, cdf
end

function sample_t_from_cdf(rng, ts, cdf, N)
    out = Vector{Float64}(undef, N)
    n = length(ts)
    @inbounds for i in 1:N
        u = rand(rng)
        j = searchsortedfirst(cdf, u); j = clamp(j, 2, n)
        c0, c1 = cdf[j-1], cdf[j]
        τ = c1 > c0 ? (u - c0)/(c1 - c0) : 0.0
        out[i] = ts[j-1] + τ*(ts[j] - ts[j-1])
    end
    return out
end

@inline function sample_p_perp(rng, F, mode::Symbol)
    σ = sqrt(F / (2 * A))
    if mode === :signed;      σ * randn(rng)
    elseif mode === :halfnormal;  σ * abs(randn(rng))
    else;                          hypot(σ*randn(rng), σ*randn(rng))   # :rayleigh
    end
end

function sample_joint(E, lb, rb, N; mode = :rayleigh, n_grid = 20_000,
                      rng = Random.default_rng())
    ts, cdf = build_t_cdf(E, lb, rb; n = n_grid)
    t   = sample_t_from_cdf(rng, ts, cdf, N)
    Fs  = Vector{Float64}(undef, N)
    @inbounds for i in 1:N; Fs[i] = abs(E(t[i])); end
    p   = [sample_p_perp(rng, Fs[i], mode) for i in 1:N]
    return t, p
end
# rng = MersenneTwister(2024)
# N = 10^6
# t, p = sample_joint(t -> sqrt(Ex_fs(t) ^ 2 + Ey_fs(t) ^ 2 + Ez_fs(t) ^ 2), center_burst_left_bound, center_burst_right_bound, N; mode = :rayleigh, rng = rng)
# theta = rand(N) .* 2pi

#--------------------

function W0(E, Ip, Z)
    F = abs(E) + 1e-50
    D = (4 * Z^3 / F)
    return (F * D^2 / (8 * pi * Z)) * exp(-2 * (2 * Ip) ^ (3/2) / (3 * F))
end

function W1(p⊥, E, Ip)
    F = abs(E) + 1e-50
    return sqrt(2 * Ip) / (pi * F) * exp(- (p⊥^2) * sqrt(2 * Ip) / F)
end

W(E, p⊥, Ip, Z) = W0(E, Ip, Z) * W1(p⊥, E, Ip)

# Define the function of Movement
F1(E, Z, x, y, z, rj) = -E - Z * rj / (x^2 + y^2 + z^2 + 0.0 + 1e-5) ^ (3 / 2)

# Core Parameters
Z = 1.0
Ip = 0.5

# CTMC Parameters
Δt = 0.25
filter_threshold = 0.01
hard_recolli_threshold = 0.5
p_min = -1.0
p_max = 1.0
p_delta = 0.005

# error estimation (for 2)
err_r_threshold = 1e-1
err_v_threshold = 1e-4
# hybrid_switch_radius = 1.5
hybrid_switch_radius = 2.5

# Define the Laser. 
E_fs = 0.0533
E_thz = 0.00005 * 10
E_dc = 0.0005 * 0
ω_fs = 0.05693
ω_thz = ω_fs / 5
ellipticity = 0.0
# ellipticity = 0.5

nc = 6
# nc = 2
nc_thz = 1
tau_fs = 2 * nc_thz * pi / ω_thz
cep = 0.5pi
# cep = 0

# create runtime for CTMC
trajs_num = 2000
tmax = 2 * nc * pi / ω_fs + 2 * nc_thz * pi / ω_thz * 2
t_num = Int64(tmax ÷ Δt) + 1
rt = create_ctmc_rt(trajs_num, t_num, p_min, p_max, p_delta)
rt_zero = create_ctmc_rt(trajs_num, t_num, p_min, p_max, p_delta)


# t-data for Field
tasks_num = 64
# task_id = 16
for task_id = 1: tasks_num

println("task_id = $task_id")
tau_list = get_1c_thz_delay_list_ok(ω_fs, tau_fs, nc, ω_thz, samples_num=tasks_num, nc_thz=nc_thz)
tau_thz = tau_list[task_id]

Ex_fs, Ey_fs, Ez_fs, _ = light_pulse_stable(ω_fs, E_fs, nc, tau_fs; ellipticity=ellipticity, phase1=0.5pi+cep, phase2=cep)
E_thz_1, E_thz_2, E_thz_3, tmax_thz = light_pulse_stable(ω_thz, E_thz, nc_thz, tau_thz; pulse_shape="sin2", phase1=0.5pi)
field_thz = let ex=Ex_fs, ey=Ey_fs, ethz=E_thz_1
    t -> (ex(t), ey(t) + ethz(t), 0.0)
end
field_zero = let ex=Ex_fs, ey=Ey_fs
    t -> (ex(t), ey(t), 0.0)
end
E_window = dc_bias(1.0, 0, tau_fs, tmax, tmax * 2)
E_applied(t) = (E_thz_1(t)) #* E_window(t)

At_data_xyz, Et_data, ts, = create_tdata(tmax, 0, Δt, Ex_fs, t -> Ey_fs(t) + E_applied(t), no_light)
At_data_xyz_hf, Et_data_hf, ts_hf, = create_tdata(tmax, Δt/2, Δt, Ex_fs, t -> Ey_fs(t) + E_applied(t), no_light)
At_data_xyz_no_thz, Et_data_no_thz, = create_tdata(tmax, 0, Δt, Ex_fs, t -> Ey_fs(t), no_light)
At_data_xyz_hf_no_thz, Et_data_hf_no_thz, = create_tdata(tmax, Δt/2, Δt, Ex_fs, t -> Ey_fs(t), no_light)

fs_thz_fig = plot_fs_thz_figure(Ex_fs, Ey_fs, E_applied, ts, thz_ratio=400)
mid_point = tau_fs + nc*pi/ω_fs
center_burst_left_bound = mid_point - 0.5 * pi/ω_fs
center_burst_right_bound = mid_point + 0.5 * pi/ω_fs
vline!(fs_thz_fig, [center_burst_left_bound, center_burst_right_bound], ls=:dashdot, label="mid")
plot!(fs_thz_fig, ts, -get_integral(E_applied.(ts), Δt), label="At_thz")
fs_thz_fig

# create the Et_data_one_cycle_burst
Et_data_one_cycle_burst = deepcopy(Et_data)
for it = 1: t_num
    t = ts[it]
    if t <= center_burst_left_bound || t >= center_burst_right_bound
    # if t <= center_burst_left_bound || t >= (mid_point + 1.5 * pi/ω_fs)
        Et_data_one_cycle_burst[1][it] = 0.0
        Et_data_one_cycle_burst[2][it] = 0.0
        Et_data_one_cycle_burst[3][it] = 0.0
    end
end

# create workspace for CTMC hybrid algorithm
workspace = CTMCHybridWorkspace(rt; precleared=true)
workspace_zero = CTMCHybridWorkspace(rt_zero; precleared=true)


# buffer to store
# hard_recolli_trajs_ti_zero = []
# hard_recolli_trajs_pv_zero = []
# hard_recolli_trajs_theta_zero = []

all_asym_filter_flag = Bool[]
all_asym_filter_flag_zero = Bool[]
all_trajs_ti = Int64[]
all_trajs_pv = Float64[]
all_trajs_theta = Float64[]
all_start_points = Float64[]
all_err_r = []
all_err_v = []
all_weight = Float64[]
all_delta_py_data = Float64[]
all_delta_py_data_flag = Int64[]
py_ave_varying_list = Float64[]

# start mainloop for $max_m times
max_m = 500
rng = MersenneTwister(2024)
for m = 1: max_m
# m = 1
    println("m = $m / $max_m")

    # sampling by the possibility distribution
    ts_cc, pv_cc = sample_joint(t -> sqrt(Ex_fs(t) ^ 2 + Ey_fs(t) ^ 2 + Ez_fs(t) ^ 2), center_burst_left_bound, center_burst_right_bound, trajs_num; mode = :rayleigh, rng = rng)
    theta_cc = rand(trajs_num) .* 2pi
    tid_cc = [round(Int64, (t - first(ts)) / Δt) + 1 for t in ts_cc]
    # make sure that update_start_point using Et_data_no_thz !! (because THz wave will modify slightly the exit point)
    update_start_point(rt, trajs_num, tid_cc, pv_cc, theta_cc, Et_data_no_thz, Ip, Z, Δt)
    update_start_point(rt_zero, trajs_num, tid_cc, pv_cc, theta_cc, Et_data_no_thz, Ip, Z, Δt)
    # remove the weight_cc to avoid double counting
    rt.weight_cc .= 1 / trajs_num
    rt_zero.weight_cc .= 1 / trajs_num

    # Mainloop for CTMC
    result = ctmc_hybrid_mainloop(
        F1, rt, t_num, trajs_num, tid_cc, Δt,
        Et_data, Et_data_hf, Z, filter_threshold; field=field_thz,
        switch_radius=hybrid_switch_radius, return_stats=true, workspace=workspace)
    result_zero = ctmc_hybrid_mainloop(
        F1, rt_zero, t_num, trajs_num, tid_cc, Δt,
        Et_data, Et_data_hf, Z, filter_threshold; field=field_zero,
        switch_radius=hybrid_switch_radius, return_stats=true, workspace=workspace_zero)

    traj_filter_flag = result.traj_filter_flag
    traj_filter_flag_zero = result_zero.traj_filter_flag

    println("Total samples: $(length(traj_filter_flag)), filtered: $(sum(traj_filter_flag)) (WITH THZ)")
    println("Total samples: $(length(traj_filter_flag_zero)), filtered: $(sum(traj_filter_flag_zero)) (ZERO)")
    
    # Add data to PMD/HHG
    add_to_pmd(rt, trajs_num, t_num, Z, traj_filter_flag)
    add_to_hhg(rt, trajs_num, t_num, Δt, tid_cc, traj_filter_flag)
    add_to_pmd(rt_zero, trajs_num, t_num, Z, traj_filter_flag_zero)
    add_to_hhg(rt_zero, trajs_num, t_num, Δt, tid_cc, traj_filter_flag_zero)

    # check the inbound electrons & hard_recolli electrons
    asym_px_data, asym_py_data, asym_pz_data, asym_filter_flag = calculate_asymptotic_momentum(rt, trajs_num, t_num, Z)
    asym_px_data_zero, asym_py_data_zero, asym_pz_data_zero, asym_filter_flag_zero = calculate_asymptotic_momentum(rt_zero, trajs_num, t_num, Z)
    
    # # statistics
    # weighted_asym_py_data = asym_py_data .* rt.weight_cc .* .!(asym_filter_flag) .* .!(traj_filter_flag)
    # asym_py_data = asym_py_data .* .!(asym_filter_flag) .* .!(traj_filter_flag)
    # weighted_asym_py_std = std(weighted_asym_py_data)
    # weighted_asym_py_mean = mean(weighted_asym_py_data)
    # weighted_asym_py_max = maximum(abs.(weighted_asym_py_data))
    # weighted_var_sigma = round(weighted_asym_py_max / weighted_asym_py_std, digits=1)
    # asym_py_std = std(asym_py_data)
    # asym_py_mean = mean(asym_py_data)
    # asym_py_max = maximum(abs.(asym_py_data))
    # var_sigma = round(asym_py_max / asym_py_std, digits=1)
    # println("Max of weighted_asym_py_data = $(weighted_asym_py_max), at $(weighted_var_sigma)-σ")
    # println("Max of asym_py_data = $(asym_py_max), at $(var_sigma)-σ")
    # Up_momentum = sqrt(2 * E_fs ^ 2 / (4 * ω_fs^2))
    # Up_momentum_10 = sqrt(2 * E_fs ^ 2 / (4 * ω_fs^2) * 10)

    # compare the contribution from each trajs to the delta p_y
    # trajs below the threshold should be omitted
    delta_py_data = zeros(Float64, trajs_num)
    delta_py_data_flag = zeros(Int64, trajs_num)  # 0: normal; 1: not inbound -> bound; 2: inbound -> not inbound; 3: always inbound
    for i = 1: trajs_num
        delta_py_data[i] = asym_py_data[i] - asym_py_data_zero[i]
        if asym_filter_flag[i] == 0 && asym_filter_flag_zero[i] == 1
            delta_py_data_flag[i] = 1
        elseif asym_filter_flag[i] == 1 && asym_filter_flag_zero[i] == 0
            delta_py_data_flag[i] = 2
        elseif asym_filter_flag[i] == 1 && asym_filter_flag_zero[i] == 1
            delta_py_data_flag[i] = 3
        elseif traj_filter_flag[i] || traj_filter_flag_zero[i]
            delta_py_data_flag[i] = 4
        end
        if delta_py_data_flag[i] != 0
            delta_py_data[i] = 0
        end
    end

    # # plot abnormal curves (diagnostics)
    # most_odd_id = findall(abs.(delta_py_data) .== maximum(abs.(delta_py_data)))[1]
    # delta_py_data_flag[most_odd_id]
    # traj_filter_flag[most_odd_id]

    # id = most_odd_id
    # stp = tid_cc[id]
    # asym_filter_flag[id]
    # traj_filter_flag[id]
    # curve_display_limit = 10
    # fig_traj_curve_2d = plot(rt.traj_data[4][id][stp + 1:end], rt.traj_data[5][id][stp + 1:end], xlimits=(-curve_display_limit, curve_display_limit), ylimits=(-curve_display_limit, curve_display_limit), aspect_ratio = :equal)
    # scatter!(fig_traj_curve_2d, [0], [0], markersize=2, markerstrokewidth=0)
    # plot!(fig_traj_curve_2d, filter_threshold .* sin.(0:0.01:2pi), filter_threshold .* cos.(0:0.01:2pi), linestyle=:dashdot)
    # plot(ts[tid_cc[id]: t_num], rt.traj_data[4][id][tid_cc[id]: t_num], ylimits=(-curve_display_limit, curve_display_limit))
    # plot(ts[tid_cc[id]: t_num], rt.traj_data[5][id][tid_cc[id]: t_num], ylimits=(-curve_display_limit, curve_display_limit))
    # plot(rt.traj_data[1][id][stp + 1:end],)
    # plot(rt.traj_data[2][id][stp + 1:end],)
    # fig_traj_curve_2d

    append!(all_asym_filter_flag, asym_filter_flag)
    append!(all_asym_filter_flag_zero, asym_filter_flag_zero)
    append!(all_delta_py_data, delta_py_data)
    append!(all_delta_py_data_flag, delta_py_data_flag)
    append!(all_trajs_ti, tid_cc)
    append!(all_trajs_pv, pv_cc)
    append!(all_trajs_theta, theta_cc)
    append!(all_start_points, rt.start_point_cc[4])
    append!(all_weight, rt.weight_cc)

    px_ave, py_ave, pz_ave = get_average_p_ctmc(rt)    
    println("py_ave = $py_ave")
    push!(py_ave_varying_list, py_ave)
end

# get the total average py
px_ave, py_ave, pz_ave = get_average_p_ctmc(rt)
px_ave_zero, py_ave_zero, pz_ave_zero = get_average_p_ctmc(rt_zero)
println("Py_average = $py_ave")
println("Py_average_zero = $py_ave_zero")

# # plot the all/inbound trajs
# display_interval = 20
# pp1 = scatter(ts[all_trajs_ti[1:display_interval:end]], all_trajs_pv[1:display_interval:end], xlabel="time", ylabel="pv", label="all", markersize=1.0, markershape=:circle, markerstrokewidth=0, markeralpha=0.5, xlimits=(center_burst_left_bound, center_burst_right_bound))
# pp2 = scatter(ts[all_trajs_ti[1:display_interval:end]], all_trajs_theta[1:display_interval:end], xlabel="time", ylabel="theta", label="all", markersize=1.0, markershape=:circle, markerstrokewidth=0, markeralpha=0.5, xlimits=(center_burst_left_bound, center_burst_right_bound))
# pp3 = scatter(all_trajs_pv[1:display_interval:end], all_trajs_theta[1:display_interval:end], xlabel="pv", ylabel="theta", label="all", markersize=1.0, markershape=:circle, markerstrokewidth=0, markeralpha=0.5)
# scatter!(pp1, ts[all_trajs_ti[findall(==(1), all_asym_filter_flag)]], all_trajs_pv[findall(==(1), all_asym_filter_flag)], xlabel="time", ylabel="pv", label="inbound", markersize=1.0, markershape=:circle, markerstrokewidth=0, markeralpha=1, xlimits=(center_burst_left_bound, center_burst_right_bound))
# scatter!(pp2, ts[all_trajs_ti[findall(==(1), all_asym_filter_flag)]], all_trajs_theta[findall(==(1), all_asym_filter_flag)], xlabel="time", ylabel="theta", label="inbound", markersize=1.0, markershape=:circle, markerstrokewidth=0, markeralpha=1, xlimits=(center_burst_left_bound, center_burst_right_bound))
# scatter!(pp3, all_trajs_pv[findall(==(1), all_asym_filter_flag)], all_trajs_theta[findall(==(1), all_asym_filter_flag)], xlabel="pv", ylabel="theta", label="inbound", markersize=1.0, markershape=:circle, markerstrokewidth=0, markeralpha=1)
# pp1

# Store Data Manually
example_name = "2026_11_2_ctmc_massive_run_$(task_id)_$(tasks_num)_$(ellipticity)_$(E_thz)_$(nc)"
h5open("./data/$example_name.h5", "w") do file
    write(file, "all_asym_filter_flag", all_asym_filter_flag)
    write(file, "all_asym_filter_flag_zero", all_asym_filter_flag_zero)
    write(file, "all_delta_py_data", all_delta_py_data)
    write(file, "all_delta_py_data_flag", all_delta_py_data_flag)
    write(file, "all_trajs_ti", all_trajs_ti)
    write(file, "all_trajs_pv", all_trajs_pv)
    write(file, "all_trajs_theta", all_trajs_theta)
    write(file, "all_start_points", all_start_points)
    write(file, "all_weight", all_weight)
    write(file, "py_ave_varying_list", py_ave_varying_list)
    write(file, "py_ave", py_ave)
    write(file, "py_ave_zero", py_ave_zero)
end

# Clear all (Important!!!)
clear_ctmc_rt(rt)
clear_ctmc_rt(rt_zero)

end