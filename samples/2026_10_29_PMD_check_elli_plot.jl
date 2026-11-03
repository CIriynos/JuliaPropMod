import Pkg
Pkg.activate(".")

using JuliaProp
using Plots
using LinearAlgebra
using HDF5
using FFTW


# Basic Parameters
Nr =            10000            # number of radial grid points
Δr =            0.2             # radial grid step size
l_num =         50              # number of angular momentum components
Δt =            0.05            # time step size
Z =             1.0             # nuclear charge
# po_func(r)  = -1 / r
# po_func =       coulomb_potiential_zero_fixed_plus(Rco=100.0) # potential function
po_func(r) =    -1 / r * exp(- r * r / (20.0 ^ 2))   # a short-range potential function, which is used to test the ITP method for getting the initial wavefunction in a short-range potential
# po_func(r) =    -1 / r * exp(- r * r / (5.0 ^ 2))   # a short-range potential function, which is used to test the ITP method for getting the initial wavefunction in a short-range potential

rmax =          Nr * Δr     
Ri_tsurf =      rmax * 0.7      # radius for t-surf method
absorb_func     = absorb_boundary_r(rmax, rmax * 0.8)  # create absorbing boundary function


# # Create Physical World & Runtime
# pw = create_physics_world_sh(Nr, l_num, Δr, Δt, po_func, Z, absorb_func)
# rt = create_tdse_rt_sh(pw);


# # Initial Wave
# init_wave_list = itp_fdsh(pw, rt, err=1e-30);           # get initial wavefunctions by imaginary time propagation
# crt_shwave = deepcopy(init_wave_list[1]);               # set the current wavefunction as the ground state
# en = get_energy_sh(init_wave_list[1], rt, pw.shgrid)    # get energy of the initial wavefunction (For H atom, should be -0.5 a.u.)


# Define the Laser. 
E_fs = 0.0533 * 1.0
E_thz = 0.00005 * 10
E_dc = 0.0005 * 0
ω_fs = 0.05693
ω_thz = ω_fs / 5
ellipticity = 0.8
# ellipticity = 0.8

nc = 2
nc_thz = 1
tau_fs = 2 * nc_thz * pi / ω_thz
cep = 0.5pi

ky_list = Float64[]
actual_At_list = Float64[]
fs_thz_fig_list = []
fig_pmd_list = []

tasks_num = 16
# task_id = get_task_id_from_cmd_args()
# task_id = 1
for task_id = 1: 16

tau_list = get_1c_thz_delay_list_ok(ω_fs, tau_fs, nc, ω_thz, samples_num=tasks_num, nc_thz=nc_thz)
tau_thz = tau_list[task_id]

Ex_fs, Ey_fs, Ez_fs, _ = light_pulse_stable(ω_fs, E_fs, nc, tau_fs; ellipticity=ellipticity, phase1=0.5pi+cep, phase2=cep)
E_thz_1, E_thz_2, E_thz_3, tmax_thz = light_pulse_stable(ω_thz, E_thz, nc_thz, tau_thz; pulse_shape="sin2", phase1=0.5pi)
E_applied(t) = (E_thz_1(t))

tmax = (2 * pi * nc / ω_fs) + (2 * pi * nc_thz / ω_thz) * 2
# tmax = (2 * pi * nc / ω_fs)
At_data_xyz, Et_data, ts, steps = create_tdata(tmax, 0, Δt, Ex_fs, t -> Ey_fs(t) + E_applied(t), no_light)
At_data_xyz_no_thz, Et_data_no_thz, _, _ = create_tdata(tmax, 0, Δt, Ex_fs, t -> Ey_fs(t), no_light)
fs_thz_fig = plot_fs_thz_figure(Ex_fs, Ey_fs, E_applied, ts, thz_ratio=100)
plot!(fs_thz_fig, ts, -get_integral(E_applied.(ts), Δt), label="At_thz")
fs_thz_fig

At_data_x = At_data_xyz[1]
At_data_y = At_data_xyz[2]
At_data_z = At_data_xyz[3]

# define k space
k_delta = 0.01
kmin = 0.01
kmax = 1.0
ks = kmin: k_delta: kmax
Nk_phi = 200
k_space = create_k_space(ks, fixed_theta(pi/2), phi_linspace(Nk_phi))

###########################

# # Main Propagation Loop of TDSE with t-surf Recording
# phi_record, dphi_record = tdse_elli_sh_mainloop_record_xy_optimized(crt_shwave, pw, rt, At_data_x, At_data_y, steps, Ri_tsurf);

# # i-surf procedure
# a_tsurff_vec = isurf_sh_vector(pw, rt, phi_record, dphi_record, crt_shwave, At_data_x, At_data_y, At_data_z, Ri_tsurf, ts, k_space, TSURF_MODE_PL, is_tsurf_added=false);

# # Store Data Manually
# example_name = "2026_10_29_PMD_check_elli_$(ellipticity)_$(task_id)"
# h5open("./data/$example_name.h5", "w") do file
#     write(file, "crt_shwave", hcat(crt_shwave...))
#     write(file, "phi_record", hcat(phi_record...))
#     write(file, "dphi_record", hcat(dphi_record...))
#     write(file, "a_tsurff_vec", a_tsurff_vec)
# end

########################

# retrieve data.
example_name = "2026_10_29_PMD_check_elli_$(ellipticity)_$(task_id)"
crt_shwave = retrieve_obj(example_name, "crt_shwave")
phi_record = retrieve_obj(example_name, "phi_record")
dphi_record = retrieve_obj(example_name, "dphi_record")
a_tsurff_vec = retrieve_mat(example_name, "a_tsurff_vec")

# plot the figure
fig_pmd = tsurf_plot_xy_momentum_spectrum_vector(a_tsurff_vec, k_space, kr_flag=false, kr_min=0.05)

kx, ky, kz = tsurf_get_average_momentum_vector_parallel(a_tsurff_vec, k_space, k_min=0.05)


push!(ky_list, ky)
push!(fs_thz_fig_list, fs_thz_fig)
push!(fig_pmd_list, fig_pmd)

At_data_thz_xyz, Et_data_thz, ts_tmp, = create_tdata(tmax, -2 * nc_thz * pi / ω_thz, Δt, no_light, t -> E_applied(t), no_light)
mid_point = tau_fs + nc * pi / ω_fs
mid_point_id = round(Int64, (mid_point - first(ts_tmp)) / Δt) + 1
push!(actual_At_list, At_data_thz_xyz[2][mid_point_id])
println(mid_point_id)

end

plot([-actual_At_list (ky_list .- ky_list[1])], labels=["At" "ky"])
