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


ap1s = []
ap2s = []
ap3s = []
tau_list = []
hhg_plt_list = []
shg_yields = []
fs_thz_fig_list = []
pmd_fig_list = []
py_ave_list = Float64[]
actual_At_list = Float64[]
pdd_list = []

# Define the function of Movement
# F1(E, Z, x, y, z, rj) = -E - Z * rj / (x^2 + y^2 + z^2 + 0.0 + 1e-5) ^ (3 / 2)
F1(E, Z, x, y, z, rj) = -E - Z * rj / (x^2 + y^2 + z^2 + 0.0 + 1e-5) ^ (3 / 2)


# Core Parameters
Z = 1.0
Ip = 0.5

# CTMC Parameters
Δt = 0.25
# Δt = 0.2
# Δt = 0.05
filter_threshold = 0.5
# filter_threshold = 2.0
# filter_threshold = 5.0
p_min = -1.0
p_max = 1.0
p_delta = 0.005

# error estimation (for 2)
err_r_threshold = 1e-1
err_v_threshold = 1e-4

# Define the Laser.
E_fs = 0.0533 * 1.0
E_thz = 0.00005 * 1
E_dc = 0.0005 * 0
ω_fs = 0.05693
ω_thz = ω_fs / 5

nc = 6
nc_thz = 1
tau_fs = 2 * nc_thz * pi / ω_thz
cep = 0.5pi
# cep = 0

# create runtime for CTMC
trajs_num = 1
# trajs_num = 5000
tmax = 2 * nc * pi / ω_fs + 2 * nc_thz * pi / ω_thz * 2
t_num = Int64(tmax ÷ Δt) + 1
rt = create_ctmc_rt(trajs_num, t_num, p_min, p_max, p_delta)
rt_zero = create_ctmc_rt(trajs_num, t_num, p_min, p_max, p_delta)


task_id = 11
tasks_num = 16
# for task_id = [1]

# t-data for Field
tau_list = get_1c_thz_delay_list_ok(ω_fs, tau_fs, nc, ω_thz, samples_num=tasks_num, nc_thz=nc_thz)
tau_thz = tau_list[task_id]

Ex_fs, Ey_fs, Ez_fs, _ = light_pulse_stable(ω_fs, E_fs, nc, tau_fs; ellipticity=0.0, phase1=0.5pi+cep, phase2=cep)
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

workspace = CTMCHybridWorkspace(rt; precleared=true)
workspace_zero = CTMCHybridWorkspace(rt_zero; precleared=true)

# for i = 1: 10
pv_max = 0.5

    t_exact = 883
    tid = round(Int, (t_exact - first(ts)) / Δt) + 1
    tid_cc = [tid]
    pv_cc = [0.1]
    theta_cc = [pi/2]

    update_start_point(rt, trajs_num, tid_cc, pv_cc, theta_cc, Et_data, Ip, Z, Δt)
    update_start_point(rt_zero, trajs_num, tid_cc, pv_cc, theta_cc, Et_data, Ip, Z, Δt)

    # # Mainloop for CTMC
    # @time traj_filter_flag = ctmc_mainloop(F1, rt, t_num, trajs_num, tid_cc, Δt, Et_data, Et_data_hf, Z, filter_threshold)
    # @time traj_filter_flag_zero = ctmc_mainloop(F1, rt_zero, t_num, trajs_num, tid_cc, Δt, Et_data_no_thz, Et_data_hf_no_thz, Z, filter_threshold)

    # result = ctmc_adaptive_mainloop(F1, rt, t_num, trajs_num, tid_cc, Δt,
    #     Et_data, Et_data_hf, Z, 0.0; field=t -> (Ex_fs(t), Ey_fs(t)+E_applied(t), 0.0), return_stats=true)
    # result_zero = ctmc_adaptive_mainloop(F1, rt_zero, t_num, trajs_num, tid_cc, Δt,
    #     Et_data, Et_data_hf, Z, 0.0; field=t -> (Ex_fs(t), Ey_fs(t), 0.0), return_stats=true)

    result = ctmc_hybrid_mainloop(
        F1, rt, t_num, trajs_num, tid_cc, Δt,
        Et_data, Et_data_hf, Z, 0.0; field=field_thz,
        switch_radius=1.5, return_stats=true, workspace=workspace)
    result_zero = ctmc_hybrid_mainloop(
        F1, rt_zero, t_num, trajs_num, tid_cc, Δt,
        Et_data, Et_data_hf, Z, 0.0; field=field_zero,
        switch_radius=1.5, return_stats=true, workspace=workspace_zero)

    traj_filter_flag = result.traj_filter_flag
    traj_filter_flag_zero = result_zero.traj_filter_flag

    println("Total samples: $(length(traj_filter_flag)), filtered: $(sum(traj_filter_flag)) (WITH THZ)")
    println("Total samples: $(length(traj_filter_flag_zero)), filtered: $(sum(traj_filter_flag_zero)) (ZERO)")

    # Add data to PMD/HHG
    add_to_pmd(rt, trajs_num, t_num, Z, traj_filter_flag)
    add_to_hhg(rt, trajs_num, t_num, Δt, tid_cc, traj_filter_flag)
    add_to_pmd(rt_zero, trajs_num, t_num, Z, traj_filter_flag_zero)
    add_to_hhg(rt_zero, trajs_num, t_num, Δt, tid_cc, traj_filter_flag_zero)

    # @show result.stats[1].fixed_steps
    # @show result.stats[1].adaptive_intervals
    # @show result.stats[1].replayed_steps
    # @show result.stats[1].adaptive.rejected_steps

    # in bound electrons
    asym_px_data, asym_py_data, asym_pz_data, asym_filter_flag = calculate_asymptotic_momentum(rt, trajs_num, t_num, Z)
    asym_filtered_ti = [tid_cc[i] for i = 1: trajs_num if asym_filter_flag[i] == true]
    asym_filtered_pv = [pv_cc[i] for i = 1: trajs_num if asym_filter_flag[i] == true]
    asym_filtered_theta = [theta_cc[i] for i = 1: trajs_num if asym_filter_flag[i] == true]

    asym_px_data_zero, asym_py_data_zero, asym_pz_data_zero, asym_filter_flag_zero = calculate_asymptotic_momentum(rt_zero, trajs_num, t_num, Z)
    asym_filtered_ti_zero = [tid_cc[i] for i = 1: trajs_num if asym_filter_flag_zero[i] == true]
    asym_filtered_pv_zero = [pv_cc[i] for i = 1: trajs_num if asym_filter_flag_zero[i] == true]
    asym_filtered_theta_zero = [theta_cc[i] for i = 1: trajs_num if asym_filter_flag_zero[i] == true]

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

    # plot abnormal curves
    most_odd_id = findall(abs.(delta_py_data) .== maximum(abs.(delta_py_data)))[1]
    delta_py_data_flag[most_odd_id]
    traj_filter_flag[most_odd_id]

    id = most_odd_id
    stp = tid_cc[id]
    asym_filter_flag[id]
    traj_filter_flag[id]
    # curve_display_limit = 250
    curve_display_limit = 40
    fig_traj_curve_2d = plot(rt.traj_data[4][id][stp + 1:end], rt.traj_data[5][id][stp + 1:end], label="THz",
        xlimits=(-curve_display_limit, curve_display_limit), ylimits=(-curve_display_limit, curve_display_limit), aspect_ratio = :equal)
    plot!(fig_traj_curve_2d, rt_zero.traj_data[4][id][stp + 1:end], rt_zero.traj_data[5][id][stp + 1:end], label="zero",
        xlimits=(-curve_display_limit, curve_display_limit), ylimits=(-curve_display_limit, curve_display_limit), aspect_ratio = :equal)
    scatter!(fig_traj_curve_2d, [0], [0], markersize=2, markerstrokewidth=0)
    plot!(fig_traj_curve_2d, filter_threshold .* sin.(0:0.01:2pi), filter_threshold .* cos.(0:0.01:2pi), linestyle=:dashdot)
    plot(rt.traj_data[1][id][stp + 1: end],)
    fig_traj_curve_pv = plot(ts[stp + 1: end], [rt.traj_data[2][id][stp + 1: end] rt_zero.traj_data[2][id][stp + 1: end]], labels=["THz" "zero"], ylabel="p_y")     # Δp_y
    fig_traj_curve_2d
# end

rt.traj_data[2][id][end] - rt_zero.traj_data[2][id][end]
asym_py_data[1] - asym_py_data_zero[1]