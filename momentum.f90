module mod_momentum
  use mod_cons
  use mod_var
  use mod_boundary
  use mod_operators
  implicit none
  private
  public :: momentum_predictor
contains

  subroutine momentum_predictor()
    integer :: i,j,k
    real(dp) :: dux,dvy,dwz,divc,muc,ro,rn,body

    if (.not.work_arrays_initialized) call initialize_work_arrays()

    associate(txx=>wk_txx,tyy=>wk_tyy,tzz=>wk_tzz,txy=>wk_txy,txz=>wk_txz,tyz=>wk_tyz, &
              visu=>wk_visu,visv=>wk_visv,visw=>wk_visw,surfu=>wk_surfu,surfv=>wk_surfv,surfw=>wk_surfw, &
              convu=>wk_convu,convv=>wk_convv,convw=>wk_convw,uc=>wk_uc,uyc=>wk_uyc,uzc=>wk_uzc, &
              fxx=>wk_fxx,fyy=>wk_fyy,fzz=>wk_fzz,fxy=>wk_fxy,fxz=>wk_fxz,fyz=>wk_fyz)

    ! Cell-centred velocity is normally already available from update_temperature().
    ! Recompute it only when energy is disabled or some earlier velocity update invalidated it.
    if (.not.cell_velocity_cache_valid) then
      do k=1,kmax; do j=1,jmax; do i=1,imax
        call cell_velocity_at(i,j,k,u,v,w,uc(i,j,k),uyc(i,j,k),uzc(i,j,k))
      end do; end do; end do
      call exchange_periodic(uc);call exchange_periodic(uyc);call exchange_periodic(uzc)
      cell_velocity_cache_valid=.true.
    end if

    ! Normal viscous stresses and diagonal convective fluxes.
    do k=1,kmax; do j=1,jmax; do i=1,imax
      dux=(u(i,j,k)-u(i-1,j,k))*dxi
      dvy=(w(i,j,k)-w(i,j,k-1))*dzi
      dwz=(v(i,j,k)-v(i,j-1,k))*dyi
      divc=dux+dvy+dwz
      txx(i,j,k)=mu(i,j,k)*(2.0_dp*dux-(2.0_dp/3.0_dp)*divc)
      tyy(i,j,k)=mu(i,j,k)*(2.0_dp*dvy-(2.0_dp/3.0_dp)*divc)
      tzz(i,j,k)=mu(i,j,k)*(2.0_dp*dwz-(2.0_dp/3.0_dp)*divc)
      fxx(i,j,k)=rho(i,j,k)*uc(i,j,k)*uc(i,j,k)
      fyy(i,j,k)=rho(i,j,k)*uyc(i,j,k)*uyc(i,j,k)
      fzz(i,j,k)=rho(i,j,k)*uzc(i,j,k)*uzc(i,j,k)
    end do; end do; end do
    call exchange_periodic(txx);call exchange_periodic(tyy);call exchange_periodic(tzz)
    call exchange_periodic(fxx);call exchange_periodic(fyy);call exchange_periodic(fzz)

    ! tau_xy (physical x-y): i-face / k-face, j at cell centre.
    do j=1,jmax; do i=1,imax
      muc=0.5_dp*(mu(i,j,1)+mu(i+1,j,1))
      txy(i,j,0)=muc*u(i,j,1)/(0.5_dp*dz)
      do k=1,kmax-1
        muc=0.25_dp*(mu(i,j,k)+mu(i+1,j,k)+mu(i,j,k+1)+mu(i+1,j,k+1))
        txy(i,j,k)=muc*((w(i+1,j,k)-w(i,j,k))*dxi+(u(i,j,k+1)-u(i,j,k))*dzi)
      end do
      txy(i,j,kmax)=0.0_dp
    end do; end do

    ! tau_xz: i-face / j-face, k at cell centre.
    do k=1,kmax; do j=1,jmax; do i=1,imax
      muc=0.25_dp*(mu(i,j,k)+mu(i+1,j,k)+mu(i,j+1,k)+mu(i+1,j+1,k))
      txz(i,j,k)=muc*((v(i+1,j,k)-v(i,j,k))*dxi+(u(i,j+1,k)-u(i,j,k))*dyi)
    end do; end do; end do

    ! tau_yz (physical y-z): j-face / k-face, i at cell centre.
    do j=1,jmax; do i=1,imax
      muc=0.5_dp*(mu(i,j,1)+mu(i,j+1,1))
      tyz(i,j,0)=muc*v(i,j,1)/(0.5_dp*dz)
      do k=1,kmax-1
        muc=0.25_dp*(mu(i,j,k)+mu(i,j+1,k)+mu(i,j,k+1)+mu(i,j+1,k+1))
        tyz(i,j,k)=muc*((w(i,j+1,k)-w(i,j,k))*dyi+(v(i,j,k+1)-v(i,j,k))*dzi)
      end do
      tyz(i,j,kmax)=0.0_dp
    end do; end do
    call exchange_periodic(txy);call exchange_periodic(txz);call exchange_periodic(tyz)

    ! Cross convective flux rho*u_x*u_y.
    do j=1,jmax; do i=1,imax
      fxy(i,j,0)=0.0_dp
      do k=1,kmax-1
        muc=0.25_dp*(rho(i,j,k)+rho(i+1,j,k)+rho(i,j,k+1)+rho(i+1,j,k+1))
        fxy(i,j,k)=muc*0.5_dp*(u(i,j,k)+u(i,j,k+1))*0.5_dp*(w(i,j,k)+w(i+1,j,k))
      end do
      fxy(i,j,kmax)=fxy(i,j,kmax-1)
    end do; end do

    ! Cross convective flux rho*u_x*u_z.
    do k=1,kmax; do j=1,jmax; do i=1,imax
      muc=0.25_dp*(rho(i,j,k)+rho(i+1,j,k)+rho(i,j+1,k)+rho(i+1,j+1,k))
      fxz(i,j,k)=muc*0.5_dp*(u(i,j,k)+u(i,j+1,k))*0.5_dp*(v(i,j,k)+v(i+1,j,k))
    end do; end do; end do

    ! Cross convective flux rho*u_y*u_z.
    do j=1,jmax; do i=1,imax
      fyz(i,j,0)=0.0_dp
      do k=1,kmax-1
        muc=0.25_dp*(rho(i,j,k)+rho(i,j+1,k)+rho(i,j,k+1)+rho(i,j+1,k+1))
        fyz(i,j,k)=muc*0.5_dp*(w(i,j,k)+w(i,j+1,k))*0.5_dp*(v(i,j,k)+v(i,j,k+1))
      end do
      fyz(i,j,kmax)=fyz(i,j,kmax-1)
    end do; end do
    call exchange_periodic(fxy);call exchange_periodic(fxz);call exchange_periodic(fyz)

    ! Viscous, convective and surface forces on x faces (u).
    do k=1,kmax; do j=1,jmax; do i=1,imax
      visu(i,j,k)=(txx(i+1,j,k)-txx(i,j,k))*dxi+(txy(i,j,k)-txy(i,j,k-1))*dzi &
                  +(txz(i,j,k)-txz(i,j-1,k))*dyi
      convu(i,j,k)=(fxx(i+1,j,k)-fxx(i,j,k))*dxi+(fxy(i,j,k)-fxy(i,j,k-1))*dzi &
                   +(fxz(i,j,k)-fxz(i,j-1,k))*dyi
      surfu(i,j,k)=0.5_dp*(mu_phi(i,j,k)+mu_phi(i+1,j,k))*(phi(i+1,j,k)-phi(i,j,k))*dxi
    end do; end do; end do

    ! Physical z faces (v).
    do k=1,kmax; do j=1,jmax; do i=1,imax
      visv(i,j,k)=(tzz(i,j+1,k)-tzz(i,j,k))*dyi+(txz(i,j,k)-txz(i-1,j,k))*dxi &
                  +(tyz(i,j,k)-tyz(i,j,k-1))*dzi
      convv(i,j,k)=(fzz(i,j+1,k)-fzz(i,j,k))*dyi+(fxz(i,j,k)-fxz(i-1,j,k))*dxi &
                   +(fyz(i,j,k)-fyz(i,j,k-1))*dzi
      surfv(i,j,k)=0.5_dp*(mu_phi(i,j,k)+mu_phi(i,j+1,k))*(phi(i,j+1,k)-phi(i,j,k))*dyi
    end do; end do; end do

    ! Vertical y faces (w); predictor forces are evaluated on internal faces.
    do k=1,kmax-1; do j=1,jmax; do i=1,imax
      visw(i,j,k)=(tyy(i,j,k+1)-tyy(i,j,k))*dzi+(txy(i,j,k)-txy(i-1,j,k))*dxi &
                  +(tyz(i,j,k)-tyz(i,j-1,k))*dyi
      convw(i,j,k)=(fyy(i,j,k+1)-fyy(i,j,k))*dzi+(fxy(i,j,k)-fxy(i-1,j,k))*dxi &
                   +(fyz(i,j,k)-fyz(i,j-1,k))*dyi
      surfw(i,j,k)=0.5_dp*(mu_phi(i,j,k)+mu_phi(i,j,k+1))*(phi(i,j,k+1)-phi(i,j,k))*dzi
    end do; end do; end do
    convw(:,:,0)=0.0_dp; convw(:,:,kmax)=convw(:,:,kmax-1)
    visw(:,:,0)=0.0_dp; visw(:,:,kmax)=0.0_dp
    surfw(:,:,0)=0.0_dp; surfw(:,:,kmax)=0.0_dp

    ! Conservative variable-density momentum predictor.
    do k=1,kmax; do j=1,jmax; do i=1,imax
      ro=0.5_dp*(rho_old(i,j,k)+rho_old(i+1,j,k)); rn=0.5_dp*(rho(i,j,k)+rho(i+1,j,k))
      body=rn*gravity_x
      ustar(i,j,k)=(ro*u(i,j,k)+dt*(-convu(i,j,k)+visu(i,j,k)+surfu(i,j,k)+body))/max(rn,1.0e-30_dp)

      ro=0.5_dp*(rho_old(i,j,k)+rho_old(i,j+1,k)); rn=0.5_dp*(rho(i,j,k)+rho(i,j+1,k))
      body=rn*gravity_z
      vstar(i,j,k)=(ro*v(i,j,k)+dt*(-convv(i,j,k)+visv(i,j,k)+surfv(i,j,k)+body))/max(rn,1.0e-30_dp)
    end do; end do; end do

    do k=1,kmax-1; do j=1,jmax; do i=1,imax
      ro=0.5_dp*(rho_old(i,j,k)+rho_old(i,j,k+1)); rn=0.5_dp*(rho(i,j,k)+rho(i,j,k+1))
      body=rn*gravity_y
      wstar(i,j,k)=(ro*w(i,j,k)+dt*(-convw(i,j,k)+visw(i,j,k)+surfw(i,j,k)+body))/max(rn,1.0e-30_dp)
    end do; end do; end do
    wstar(:,:,0)=0.0_dp
    wstar(:,:,kmax)=wstar(:,:,kmax-1)

    call apply_velocity_bc(ustar,vstar,wstar,.false.)

    end associate
  end subroutine momentum_predictor

end module mod_momentum
