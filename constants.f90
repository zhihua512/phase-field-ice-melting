module mod_cons
  use iso_fortran_env, only: real64
  implicit none
  integer, parameter :: dp = real64

  ! ---------------------------------------------------------------------------
  ! MPI pencil decomposition.  These two integers must multiply to the number
  ! of MPI ranks passed to mpirun and must divide ITOT and JTOT, respectively.
  ! Example for 25 ranks: dims=(/5,5/).
  ! ---------------------------------------------------------------------------
  integer, parameter :: ndims = 2
  integer, dimension(ndims), parameter :: dims = (/5,5/)
  integer, parameter :: number_of_processors = dims(1)*dims(2)

  ! Storage-coordinate mapping:
  !     i  <-> physical x  (periodic)
  !     j  <-> physical z  (periodic)
  !     k  <-> physical y  (vertical, wall/outlet)
  ! Thus the physical grid is Nx x Ny x Nz = ITOT x KTOT x JTOT.
  integer, parameter :: itot = 75
  integer, parameter :: jtot = 75
  integer, parameter :: ktot = 50
  integer, parameter :: imax = itot/dims(1)
  integer, parameter :: jmax = jtot/dims(2)
  integer, parameter :: kmax = ktot
  integer, parameter :: i1 = imax+1, j1 = jmax+1, k1 = kmax+1

  ! Experimental-melting domain: 6 mm (x) x 4 mm (y vertical) x 6 mm (z).
  ! x and z remain periodic; the hot plate is at y=0 and the top thermal
  ! boundary is held at the ambient temperature.
  real(dp), parameter :: lx = 6.0e-3_dp
  real(dp), parameter :: lz_periodic = 6.0e-3_dp
  real(dp), parameter :: ly_vertical = 4.0e-3_dp

  ! Storage spacings: dx for i=x, dy for j=physical z, dz for k=physical y.
  real(dp), parameter :: dx = lx/real(itot,dp)
  real(dp), parameter :: dy = lz_periodic/real(jtot,dp)
  real(dp), parameter :: dz = ly_vertical/real(ktot,dp)
  real(dp), parameter :: dxi = 1.0_dp/dx
  real(dp), parameter :: dyi = 1.0_dp/dy
  real(dp), parameter :: dzi = 1.0_dp/dz
  real(dp), parameter :: dx2 = dx*dx, dy2 = dy*dy, dz2 = dz*dz
  real(dp), parameter :: pi = acos(-1.0_dp)

  ! Time-stepping settings for the example run.
  real(dp), parameter :: dt_default = 1.0e-6_dp
  integer, parameter :: nsteps_default = 10000
  integer, parameter :: print_every_default = 1000
  integer, parameter :: save_every_default = 1000
  integer, parameter :: finite_every_default = 1000

  ! Model switches.
  logical, parameter :: enable_phase_change = .true.
  logical, parameter :: enable_energy = .true.
  logical, parameter :: enable_flow = .true.
  logical, parameter :: clip_phase_fields = .true.
  logical, parameter :: enable_curvature_correction = .false.
  logical, parameter :: enable_solid_gated_ch_diffusion = .false.
  logical, parameter :: enable_smooth_rigid_ice_projection = .true.
  ! Optional divergence correction after the rigid-body velocity blend.
  logical, parameter :: enable_second_projection_after_rigid = .true.
  integer, parameter :: rigid_weight_power = 4

  ! Rigid-body degrees of freedom; vertical translation is always enabled.
  logical, parameter :: enable_horizontal_translation = .false.
  logical, parameter :: enable_ice_rotation = .false.

  ! Temperatures.
  real(dp), parameter :: t_melt = 273.0_dp
  real(dp), parameter :: t_ice_initial = t_melt - 30.0_dp
  real(dp), parameter :: t_hot_initial = t_melt + 30.0_dp
  real(dp), parameter :: t_bottom_wall = t_melt + 30.0_dp
  real(dp), parameter :: t_top_wall = t_melt + 30.0_dp
  logical, parameter :: top_fixed_temperature_bc = .true.

  ! Material properties (SI units).
  real(dp), parameter :: rho_air_value = 1.0_dp
  real(dp), parameter :: rho_water_value = 1000.0_dp
  real(dp), parameter :: rho_ice_value = 900.0_dp
  real(dp), parameter :: mu_air_value = 1.6e-5_dp
  real(dp), parameter :: mu_water_value = 1.0e-3_dp
  real(dp), parameter :: mu_ice_value = mu_water_value
  real(dp), parameter :: k_air_value = 0.0209_dp
  real(dp), parameter :: k_water_value = 0.5918_dp
  real(dp), parameter :: k_ice_value = 2.25_dp
  real(dp), parameter :: cp_air_value = 1000.0_dp
  real(dp), parameter :: cp_water_value = 4200.0_dp
  real(dp), parameter :: cp_ice_value = 2018.0_dp

  ! Allen-Cahn / Cahn-Hilliard parameters.
  real(dp), parameter :: m_c = 2.00e-3_dp*2377.5_dp
  real(dp), parameter :: sigma_c = 3.17e-2_dp
  real(dp), parameter :: xi_c_value = 4.00e-5/0.5_dp
  real(dp), parameter :: m_phi = 2.50e-11_dp/100.0_dp
  real(dp), parameter :: sigma_phi_value = 7.28e-2_dp
  real(dp), parameter :: xi_phi_value = 4.00e-5/0.5_dp
  real(dp), parameter :: latent_vol_value = 3.34e8_dp
  real(dp), parameter :: w_a = 3.0_dp*sigma_c/xi_c_value

  ! Gravity in PHYSICAL coordinates (x,y,z).  Storage k is physical y.
  real(dp), parameter :: gravity_x = 0.0_dp
  real(dp), parameter :: gravity_y = -9.8_dp
  real(dp), parameter :: gravity_z = 0.0_dp

  ! Wetting / prescribed contact-angle relaxation.
  real(dp), parameter :: contact_angle_deg = 79.0_dp
  logical, parameter :: enable_contact_angle_relaxation = .true.
  real(dp), parameter :: contact_angle_relaxation_time = 0.2_dp
  logical, parameter :: wetting_only_liquid = .true.

  ! Experimental 3-D ice-drop geometry reconstructed from the supplied
  ! 100-node side-view profile. The measured profile is revolved about the
  ! vertical y axis through (droplet_xc,droplet_zc). The tabulated profile
  ! corresponds to an approximately 10.0 uL ice droplet.
  real(dp), parameter :: droplet_xc = 0.5_dp*lx
  real(dp), parameter :: droplet_zc = 0.5_dp*lz_periodic
  integer, parameter :: n_profile_nodes = 100
  real(dp), dimension(n_profile_nodes), parameter :: profile_y = (/ &
      0.0000000000e+00_dp, 4.7527515200e-05_dp, 9.5055030500e-05_dp, 1.4258254570e-04_dp, &
      1.9011006100e-04_dp, 2.3763757620e-04_dp, 2.8516509150e-04_dp, 3.3269260670e-04_dp, &
      3.8022012200e-04_dp, 4.2774763720e-04_dp, 4.7527515250e-04_dp, 5.2280266770e-04_dp, &
      5.7033018300e-04_dp, 6.1785769820e-04_dp, 6.6538521340e-04_dp, 7.1291272870e-04_dp, &
      7.6044024390e-04_dp, 8.0796775920e-04_dp, 8.5549527440e-04_dp, 9.0302278970e-04_dp, &
      9.5055030490e-04_dp, 9.9807782020e-04_dp, 1.0456053354e-03_dp, 1.0931328507e-03_dp, &
      1.1406603659e-03_dp, 1.1881878811e-03_dp, 1.2357153964e-03_dp, 1.2832429116e-03_dp, &
      1.3307704269e-03_dp, 1.3782979421e-03_dp, 1.4258254574e-03_dp, 1.4733529726e-03_dp, &
      1.5208804879e-03_dp, 1.5684080031e-03_dp, 1.6159355184e-03_dp, 1.6634630336e-03_dp, &
      1.7109905489e-03_dp, 1.7585180641e-03_dp, 1.8060455793e-03_dp, 1.8535730946e-03_dp, &
      1.9011006098e-03_dp, 1.9129824887e-03_dp, 1.9248643675e-03_dp, 1.9367462463e-03_dp, &
      1.9486281251e-03_dp, 1.9605100039e-03_dp, 1.9723918827e-03_dp, 1.9842737615e-03_dp, &
      1.9961556403e-03_dp, 2.0080375191e-03_dp, 2.0199193980e-03_dp, 2.0318012768e-03_dp, &
      2.0436831556e-03_dp, 2.0555650344e-03_dp, 2.0674469132e-03_dp, 2.0793287920e-03_dp, &
      2.0912106708e-03_dp, 2.1030925496e-03_dp, 2.1149744284e-03_dp, 2.1268563073e-03_dp, &
      2.1387381861e-03_dp, 2.1448314573e-03_dp, 2.1509247284e-03_dp, 2.1570179996e-03_dp, &
      2.1631112708e-03_dp, 2.1692045420e-03_dp, 2.1752978132e-03_dp, 2.1813910844e-03_dp, &
      2.1874843556e-03_dp, 2.1935776267e-03_dp, 2.1996708979e-03_dp, 2.2057641691e-03_dp, &
      2.2118574403e-03_dp, 2.2179507115e-03_dp, 2.2240439827e-03_dp, 2.2301372539e-03_dp, &
      2.2362305250e-03_dp, 2.2423237962e-03_dp, 2.2484170674e-03_dp, 2.2545103386e-03_dp, &
      2.2606036098e-03_dp, 2.2666968810e-03_dp, 2.2727901521e-03_dp, 2.2788834233e-03_dp, &
      2.2849766945e-03_dp, 2.2910699657e-03_dp, 2.2971632369e-03_dp, 2.3032565081e-03_dp, &
      2.3093497793e-03_dp, 2.3154430504e-03_dp, 2.3215363216e-03_dp, 2.3276295928e-03_dp, &
      2.3337228640e-03_dp, 2.3398161352e-03_dp, 2.3459094064e-03_dp, 2.3520026776e-03_dp, &
      2.3580959487e-03_dp, 2.3641892199e-03_dp, 2.3702824911e-03_dp, 2.3763757623e-03_dp /)
  real(dp), dimension(n_profile_nodes), parameter :: profile_r = (/ &
      1.4292911196e-03_dp, 1.4276314222e-03_dp, 1.4259717248e-03_dp, 1.4243120274e-03_dp, &
      1.4226523300e-03_dp, 1.4209926326e-03_dp, 1.4193329352e-03_dp, 1.4177406866e-03_dp, &
      1.4160135404e-03_dp, 1.4121042914e-03_dp, 1.4101270694e-03_dp, 1.4094988142e-03_dp, &
      1.4074517535e-03_dp, 1.4011072369e-03_dp, 1.3933254158e-03_dp, 1.3840495202e-03_dp, &
      1.3745291888e-03_dp, 1.3696173192e-03_dp, 1.3673026499e-03_dp, 1.3640038335e-03_dp, &
      1.3539830585e-03_dp, 1.3380741365e-03_dp, 1.3218349187e-03_dp, 1.3038234256e-03_dp, &
      1.2853083230e-03_dp, 1.2680598310e-03_dp, 1.2500775596e-03_dp, 1.2276839023e-03_dp, &
      1.1994845578e-03_dp, 1.1697857672e-03_dp, 1.1410664964e-03_dp, 1.1116902345e-03_dp, &
      1.0803052932e-03_dp, 1.0455590904e-03_dp, 1.0083527848e-03_dp, 9.7071529950e-04_dp, &
      9.3446780450e-04_dp, 8.9777358620e-04_dp, 8.5717474240e-04_dp, 8.1027290450e-04_dp, &
      7.5803666840e-04_dp, 7.4433073590e-04_dp, 7.3041582100e-04_dp, 7.1631680710e-04_dp, &
      7.0205857790e-04_dp, 6.8755475360e-04_dp, 6.7270735260e-04_dp, 6.5752385520e-04_dp, &
      6.4201174210e-04_dp, 6.2617849370e-04_dp, 6.1003159060e-04_dp, 5.9357851310e-04_dp, &
      5.7682674180e-04_dp, 5.5978375710e-04_dp, 5.4245703970e-04_dp, 5.2473191970e-04_dp, &
      5.0651695240e-04_dp, 4.8785445560e-04_dp, 4.6878674720e-04_dp, 4.4935614480e-04_dp, &
      4.2960496650e-04_dp, 4.1936555420e-04_dp, 4.0905867140e-04_dp, 3.9869002520e-04_dp, &
      3.8826447740e-04_dp, 3.7769253630e-04_dp, 3.6693097700e-04_dp, 3.5600810070e-04_dp, &
      3.4495220850e-04_dp, 3.3379160180e-04_dp, 3.2255458180e-04_dp, 3.1126944960e-04_dp, &
      2.9996450660e-04_dp, 2.8866805400e-04_dp, 2.7740839300e-04_dp, 2.6621382480e-04_dp, &
      2.5510351880e-04_dp, 2.4401206150e-04_dp, 2.3292060420e-04_dp, 2.2182914680e-04_dp, &
      2.1073768950e-04_dp, 1.9964623220e-04_dp, 1.8855477490e-04_dp, 1.7746331750e-04_dp, &
      1.6637186020e-04_dp, 1.5528040280e-04_dp, 1.4418894550e-04_dp, 1.3309748810e-04_dp, &
      1.2200603070e-04_dp, 1.1091457340e-04_dp, 9.9823116000e-05_dp, 8.8731658700e-05_dp, &
      7.7640201400e-05_dp, 6.6548744100e-05_dp, 5.5457286800e-05_dp, 4.4365829500e-05_dp, &
      3.3274372100e-05_dp, 2.2182914800e-05_dp, 1.1091457400e-05_dp, 0.0000000000e+00_dp /)
  real(dp), parameter :: droplet_height = profile_y(n_profile_nodes)

  ! Initial apparent contact angle associated with the supplied experimental profile.
  real(dp), parameter :: contact_angle_initial_deg = 88.0_dp

  character(len=*), parameter :: datadir = 'data/'
end module mod_cons
