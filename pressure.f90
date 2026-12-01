module mod_pressure
  use mod_cons
  use mod_var
  use mod_boundary
  use mod_operators
  use mod_solver
  use mpi
  use mod_global
  implicit none
  private
  public :: solve_pressure_and_correct, pressure_residual
  public :: second_projection_after_rigid, global_divergence_error
  public :: last_second_res, last_second_div_before, last_second_div_after, last_second_du_max
  real(dp) :: last_second_res=0.0_dp
  real(dp) :: last_second_div_before=0.0_dp
  real(dp) :: last_second_div_after=0.0_dp
  real(dp) :: last_second_du_max=0.0_dp
contains

  subroutine build_pressure_rhs()
    integer :: i,j,k
    real(dp) :: rho0,base,fxr,fxl,fzr,fzl,fyt,fyb,rf,cf,split
    rho0=min(rho_air_value,rho_water_value)
    do k=1,kmax; do j=1,jmax; do i=1,imax
      base=(div_velocity_at(i,j,k,ustar,vstar,wstar)-sdiv(i,j,k))/dt

      rf=0.5_dp*(rho(i,j,k)+rho(i+1,j,k)); cf=1.0_dp-rho0/max(rf,1.0e-30_dp)
      fxr=cf*(phat(i+1,j,k)-phat(i,j,k))*dxi
      rf=0.5_dp*(rho(i-1,j,k)+rho(i,j,k)); cf=1.0_dp-rho0/max(rf,1.0e-30_dp)
      fxl=cf*(phat(i,j,k)-phat(i-1,j,k))*dxi

      rf=0.5_dp*(rho(i,j,k)+rho(i,j+1,k)); cf=1.0_dp-rho0/max(rf,1.0e-30_dp)
      fzr=cf*(phat(i,j+1,k)-phat(i,j,k))*dyi
      rf=0.5_dp*(rho(i,j-1,k)+rho(i,j,k)); cf=1.0_dp-rho0/max(rf,1.0e-30_dp)
      fzl=cf*(phat(i,j,k)-phat(i,j-1,k))*dyi

      if (k < kmax) then
        rf=0.5_dp*(rho(i,j,k)+rho(i,j,k+1)); cf=1.0_dp-rho0/max(rf,1.0e-30_dp)
        fyt=cf*(phat(i,j,k+1)-phat(i,j,k))*dzi
      else
        cf=1.0_dp-rho0/max(rho(i,j,k),1.0e-30_dp)
        fyt=cf*(0.0_dp-phat(i,j,k))*dzi
      end if
      if (k == 1) then
        fyb=0.0_dp
      else
        rf=0.5_dp*(rho(i,j,k-1)+rho(i,j,k)); cf=1.0_dp-rho0/max(rf,1.0e-30_dp)
        fyb=cf*(phat(i,j,k)-phat(i,j,k-1))*dzi
      end if
      split=(fxr-fxl)*dxi+(fzr-fzl)*dyi+(fyt-fyb)*dzi
      prhs(i,j,k)=rho0*base+split
    end do; end do; end do
  end subroutine build_pressure_rhs

  subroutine solve_pressure_and_correct(step)
    integer, intent(in) :: step
    integer :: i,j,k
    real(dp) :: rho0,rf,invf

    if (step == 1) then
      phat=p
    else
      phat=2.0_dp*p-p_older
    end if
    call exchange_periodic(phat)
    phat(:,:,0)=phat(:,:,1); phat(:,:,k1)=0.0_dp

    call build_pressure_rhs()
    p_before=p
    p(1:imax,1:jmax,1:kmax)=prhs(1:imax,1:jmax,1:kmax)
    call solver2d(p(1:imax,1:jmax,1:kmax),tri2_l,tri2_m,tri2_r)
    call pressure_boundary(p)

    rho0=min(rho_air_value,rho_water_value)
    ! Physical x-face velocity correction (u).
    do k=1,kmax; do j=1,jmax; do i=1,imax
      rf=0.5_dp*(rho(i,j,k)+rho(i+1,j,k)); invf=1.0_dp/max(rf,1.0e-30_dp)
      u(i,j,k)=ustar(i,j,k)-dt/rho0*(p(i+1,j,k)-p(i,j,k))*dxi &
             -dt*(invf-1.0_dp/rho0)*(phat(i+1,j,k)-phat(i,j,k))*dxi
      rf=0.5_dp*(rho(i,j,k)+rho(i,j+1,k)); invf=1.0_dp/max(rf,1.0e-30_dp)
      v(i,j,k)=vstar(i,j,k)-dt/rho0*(p(i,j+1,k)-p(i,j,k))*dyi &
             -dt*(invf-1.0_dp/rho0)*(phat(i,j+1,k)-phat(i,j,k))*dyi
    end do; end do; end do

    do k=1,kmax-1; do j=1,jmax; do i=1,imax
      rf=0.5_dp*(rho(i,j,k)+rho(i,j,k+1)); invf=1.0_dp/max(rf,1.0e-30_dp)
      w(i,j,k)=wstar(i,j,k)-dt/rho0*(p(i,j,k+1)-p(i,j,k))*dzi &
             -dt*(invf-1.0_dp/rho0)*(phat(i,j,k+1)-phat(i,j,k))*dzi
    end do; end do; end do
    do j=1,jmax; do i=1,imax
      invf=1.0_dp/max(rho(i,j,kmax),1.0e-30_dp)
      w(i,j,kmax)=wstar(i,j,kmax)-dt/rho0*(0.0_dp-p(i,j,kmax))*dzi &
             -dt*(invf-1.0_dp/rho0)*(0.0_dp-phat(i,j,kmax))*dzi
    end do; end do
    w(:,:,0)=0.0_dp

    call apply_velocity_bc(u,v,w,.true.)
    cell_velocity_cache_valid=.false.
    p_older=p_before
  end subroutine solve_pressure_and_correct


  subroutine global_divergence_error(errg)
    real(dp), intent(out) :: errg
    integer :: i,j,k
    real(dp) :: errloc,derr
    errloc=0.0_dp
    do k=1,kmax; do j=1,jmax; do i=1,imax
      derr=div_velocity_at(i,j,k,u,v,w)-sdiv(i,j,k)
      errloc=max(errloc,abs(derr))
    end do; end do; end do
    call MPI_ALLREDUCE(errloc,errg,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
  end subroutine global_divergence_error


  subroutine second_projection_after_rigid()
    ! Constant-coefficient correction used only after rigid_projection():
    !     lap(q) = rho0/dt * (div(u_rigid)-S)
    !     u_new  = u_rigid - dt/rho0 * grad(q)
    ! This correction leaves the pressure-history variables unchanged.
    integer :: i,j,k
    real(dp) :: rho0,loc,scale_loc,scale_g,lap,du_loc,du_g,duval

    rho0=min(rho_air_value,rho_water_value)
    call global_divergence_error(last_second_div_before)

    do k=1,kmax; do j=1,jmax; do i=1,imax
      qrhs_second(i,j,k)=rho0/dt * &
           (div_velocity_at(i,j,k,u,v,w)-sdiv(i,j,k))
    end do; end do; end do

    du_loc=0.0_dp
    q_second(1:imax,1:jmax,1:kmax)=qrhs_second(1:imax,1:jmax,1:kmax)
    call solver2d(q_second(1:imax,1:jmax,1:kmax),tri2_l,tri2_m,tri2_r)
    call pressure_boundary(q_second)

    ! Correct periodic x- and z-face velocities (u and v).
    do k=1,kmax; do j=1,jmax; do i=1,imax
      duval=-dt/rho0*(q_second(i+1,j,k)-q_second(i,j,k))*dxi
      u(i,j,k)=u(i,j,k)+duval; du_loc=max(du_loc,abs(duval))
      duval=-dt/rho0*(q_second(i,j+1,k)-q_second(i,j,k))*dyi
      v(i,j,k)=v(i,j,k)+duval; du_loc=max(du_loc,abs(duval))
    end do; end do; end do

    do k=1,kmax-1; do j=1,jmax; do i=1,imax
      duval=-dt/rho0*(q_second(i,j,k+1)-q_second(i,j,k))*dzi
      w(i,j,k)=w(i,j,k)+duval; du_loc=max(du_loc,abs(duval))
    end do; end do; end do
    do j=1,jmax; do i=1,imax
      duval=-dt/rho0*(0.0_dp-q_second(i,j,kmax))*dzi
      w(i,j,kmax)=w(i,j,kmax)+duval; du_loc=max(du_loc,abs(duval))
    end do; end do
    call MPI_ALLREDUCE(du_loc,du_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    last_second_du_max=du_g
    w(:,:,0)=0.0_dp

    ! Re-impose exactly the same velocity boundary conditions used by the first
    ! pressure correction.  In particular, bottom normal velocity remains zero.
    call apply_velocity_bc(u,v,w,.true.)
    cell_velocity_cache_valid=.false.
    call global_divergence_error(last_second_div_after)

    ! Residual of the second Poisson solve, for diagnostics only.
    loc=0.0_dp; scale_loc=0.0_dp
    do k=1,kmax; do j=1,jmax; do i=1,imax
      if (k == 1) then
        lap=(q_second(i+1,j,k)-2.0_dp*q_second(i,j,k)+q_second(i-1,j,k))/dx2 &
           +(q_second(i,j+1,k)-2.0_dp*q_second(i,j,k)+q_second(i,j-1,k))/dy2 &
           +(q_second(i,j,2)-q_second(i,j,1))/dz2
      else if (k == kmax) then
        lap=(q_second(i+1,j,k)-2.0_dp*q_second(i,j,k)+q_second(i-1,j,k))/dx2 &
           +(q_second(i,j+1,k)-2.0_dp*q_second(i,j,k)+q_second(i,j-1,k))/dy2 &
           +(0.0_dp-2.0_dp*q_second(i,j,k)+q_second(i,j,k-1))/dz2
      else
        lap=(q_second(i+1,j,k)-2.0_dp*q_second(i,j,k)+q_second(i-1,j,k))/dx2 &
           +(q_second(i,j+1,k)-2.0_dp*q_second(i,j,k)+q_second(i,j-1,k))/dy2 &
           +(q_second(i,j,k+1)-2.0_dp*q_second(i,j,k)+q_second(i,j,k-1))/dz2
      end if
      loc=max(loc,abs(lap-qrhs_second(i,j,k)))
      scale_loc=max(scale_loc,abs(qrhs_second(i,j,k)))
    end do; end do; end do
    call MPI_ALLREDUCE(loc,last_second_res,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    call MPI_ALLREDUCE(scale_loc,scale_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    last_second_res=last_second_res/max(scale_g,1.0_dp)
  end subroutine second_projection_after_rigid

  real(dp) function pressure_residual() result(resg)
    integer :: i,j,k
    real(dp) :: lap,loc,scale_loc,scale_g
    loc=0.0_dp; scale_loc=0.0_dp
    do k=1,kmax; do j=1,jmax; do i=1,imax
      if (k == 1) then
        lap=(p(i+1,j,k)-2.0_dp*p(i,j,k)+p(i-1,j,k))/dx2 &
           +(p(i,j+1,k)-2.0_dp*p(i,j,k)+p(i,j-1,k))/dy2 &
           +(p(i,j,2)-p(i,j,1))/dz2
      else if (k == kmax) then
        lap=(p(i+1,j,k)-2.0_dp*p(i,j,k)+p(i-1,j,k))/dx2 &
           +(p(i,j+1,k)-2.0_dp*p(i,j,k)+p(i,j-1,k))/dy2 &
           +(0.0_dp-2.0_dp*p(i,j,k)+p(i,j,k-1))/dz2
      else
        lap=(p(i+1,j,k)-2.0_dp*p(i,j,k)+p(i-1,j,k))/dx2 &
           +(p(i,j+1,k)-2.0_dp*p(i,j,k)+p(i,j-1,k))/dy2 &
           +(p(i,j,k+1)-2.0_dp*p(i,j,k)+p(i,j,k-1))/dz2
      end if
      loc=max(loc,abs(lap-prhs(i,j,k)))
      scale_loc=max(scale_loc,abs(prhs(i,j,k)))
    end do; end do; end do
    call MPI_ALLREDUCE(loc,resg,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    call MPI_ALLREDUCE(scale_loc,scale_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    resg=resg/max(scale_g,1.0_dp)
  end function pressure_residual

end module mod_pressure
