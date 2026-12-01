module mod_var
  use mod_cons
  implicit none

  real(dp) :: time_now, dt
  integer :: nsteps, print_every, save_every, finite_every

  ! Cell-centred fields, one halo in i/j and one vertical ghost on each side.
  real(dp), dimension(0:i1,0:j1,0:k1) :: phi, phi_old
  real(dp), dimension(0:i1,0:j1,0:k1) :: c, c_old
  real(dp), dimension(0:i1,0:j1,0:k1) :: temp, temp_old
  real(dp), dimension(0:i1,0:j1,0:k1) :: p, p_older, p_before, phat, prhs
  ! Work arrays for the optional post-rigid second projection.
  ! q_second is a pressure increment used only to correct velocity; it is not
  ! inserted into p/p_older.
  real(dp), dimension(0:i1,0:j1,0:k1) :: q_second, qrhs_second
  real(dp), dimension(0:i1,0:j1,0:k1) :: rho, rho_old, mu, kappa, rhocp
  ! Cached phase fractions, refreshed together with material properties.
  real(dp), dimension(0:i1,0:j1,0:k1) :: alpha_air, alpha_water, alpha_ice
  real(dp), dimension(0:i1,0:j1,0:k1) :: mu_phi
  real(dp), dimension(0:i1,0:j1,0:k1) :: r_phi, r_c, ice_source, sdiv

  ! Staggered velocities:
  ! u = physical x velocity on i-faces;
  ! v = physical z velocity on j-faces;
  ! w = physical y (vertical) velocity on k-faces.
  real(dp), dimension(0:i1,0:j1,0:k1) :: u, v, w
  real(dp), dimension(0:i1,0:j1,0:k1) :: ustar, vstar, wstar

  ! Pressure-solver lookup and work arrays.
  real(dp) :: wi(itot+15), wj(jtot+15)
  real(dp), dimension(imax,jmax) :: xyrt
  real(dp), dimension(kmax) :: tri1_l,tri1_m,tri1_r
  real(dp), dimension(kmax) :: tri2_l,tri2_m,tri2_r


  ! ------------------------------------------------------------------
  ! Persistent work arrays allocated once per MPI rank.
  ! ------------------------------------------------------------------
  logical :: work_arrays_initialized = .false.
  ! True only while wk_uc/wk_uyc/wk_uzc represent the CURRENT face velocities.
  logical :: cell_velocity_cache_valid = .false.
  real(dp), allocatable :: wk_txx(:,:,:),wk_tyy(:,:,:),wk_tzz(:,:,:)
  real(dp), allocatable :: wk_txy(:,:,:),wk_txz(:,:,:),wk_tyz(:,:,:)
  real(dp), allocatable :: wk_visu(:,:,:),wk_visv(:,:,:),wk_visw(:,:,:)
  real(dp), allocatable :: wk_surfu(:,:,:),wk_surfv(:,:,:),wk_surfw(:,:,:)
  real(dp), allocatable :: wk_convu(:,:,:),wk_convv(:,:,:),wk_convw(:,:,:)
  real(dp), allocatable :: wk_uc(:,:,:),wk_uyc(:,:,:),wk_uzc(:,:,:)
  real(dp), allocatable :: wk_fxx(:,:,:),wk_fyy(:,:,:),wk_fzz(:,:,:)
  real(dp), allocatable :: wk_fxy(:,:,:),wk_fxz(:,:,:),wk_fyz(:,:,:)

  ! Cached Thomas coefficients for the active tri2 pressure operator.
  ! xyrt and tri2_* are time-independent, hence these coefficients are too.
  real(dp), dimension(imax,jmax,kmax) :: thomas_d_cache, thomas_inv_cache
  logical :: thomas_cache_initialized = .false.

contains

  subroutine initialize_work_arrays()
    if (work_arrays_initialized) return

    allocate(wk_txx(0:i1,0:j1,0:k1),wk_tyy(0:i1,0:j1,0:k1),wk_tzz(0:i1,0:j1,0:k1))
    allocate(wk_txy(0:i1,0:j1,0:k1),wk_txz(0:i1,0:j1,0:k1),wk_tyz(0:i1,0:j1,0:k1))
    allocate(wk_visu(0:i1,0:j1,0:k1),wk_visv(0:i1,0:j1,0:k1),wk_visw(0:i1,0:j1,0:k1))
    allocate(wk_surfu(0:i1,0:j1,0:k1),wk_surfv(0:i1,0:j1,0:k1),wk_surfw(0:i1,0:j1,0:k1))
    allocate(wk_convu(0:i1,0:j1,0:k1),wk_convv(0:i1,0:j1,0:k1),wk_convw(0:i1,0:j1,0:k1))
    allocate(wk_uc(0:i1,0:j1,0:k1),wk_uyc(0:i1,0:j1,0:k1),wk_uzc(0:i1,0:j1,0:k1))
    allocate(wk_fxx(0:i1,0:j1,0:k1),wk_fyy(0:i1,0:j1,0:k1),wk_fzz(0:i1,0:j1,0:k1))
    allocate(wk_fxy(0:i1,0:j1,0:k1),wk_fxz(0:i1,0:j1,0:k1),wk_fyz(0:i1,0:j1,0:k1))

    ! Initialize work arrays.
    wk_txx=0.0_dp; wk_tyy=0.0_dp; wk_tzz=0.0_dp
    wk_txy=0.0_dp; wk_txz=0.0_dp; wk_tyz=0.0_dp
    wk_visu=0.0_dp; wk_visv=0.0_dp; wk_visw=0.0_dp
    wk_surfu=0.0_dp; wk_surfv=0.0_dp; wk_surfw=0.0_dp
    wk_convu=0.0_dp; wk_convv=0.0_dp; wk_convw=0.0_dp
    wk_uc=0.0_dp; wk_uyc=0.0_dp; wk_uzc=0.0_dp
    wk_fxx=0.0_dp; wk_fyy=0.0_dp; wk_fzz=0.0_dp
    wk_fxy=0.0_dp; wk_fxz=0.0_dp; wk_fyz=0.0_dp
    work_arrays_initialized = .true.
  end subroutine initialize_work_arrays

  subroutine read_runtime_settings()
    character(len=128) :: val
    integer :: ios, stat

    dt = dt_default
    nsteps = nsteps_default
    print_every = print_every_default
    save_every = save_every_default
    finite_every = finite_every_default

    call get_environment_variable('SIM_DT', val, status=stat)
    if (stat == 0 .and. len_trim(val) > 0) then
      read(val,*,iostat=ios) dt
      if (ios /= 0) dt = dt_default
    end if

    call get_environment_variable('SIM_NSTEPS', val, status=stat)
    if (stat == 0 .and. len_trim(val) > 0) then
      read(val,*,iostat=ios) nsteps
      if (ios /= 0) nsteps = nsteps_default
    end if

    call get_environment_variable('SIM_PRINT_EVERY', val, status=stat)
    if (stat == 0 .and. len_trim(val) > 0) then
      read(val,*,iostat=ios) print_every
      if (ios /= 0) print_every = print_every_default
    end if

    call get_environment_variable('SIM_SAVE_EVERY', val, status=stat)
    if (stat == 0 .and. len_trim(val) > 0) then
      read(val,*,iostat=ios) save_every
      if (ios /= 0) save_every = save_every_default
    end if

    call get_environment_variable('SIM_FINITE_EVERY', val, status=stat)
    if (stat == 0 .and. len_trim(val) > 0) then
      read(val,*,iostat=ios) finite_every
      if (ios /= 0) finite_every = finite_every_default
    end if
  end subroutine read_runtime_settings

end module mod_var
