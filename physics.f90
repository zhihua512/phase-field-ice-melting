module mod_physics
  use mod_cons
  use mod_var
  use mod_boundary
  use mod_operators
  implicit none
  private
  public :: update_properties, update_temperature
contains

  subroutine update_properties()
    integer :: i,j,k
    real(dp) :: aa,aw,ai,cp
    do k=1,kmax; do j=1,jmax; do i=1,imax
      call phase_fractions_at(phi(i,j,k),c(i,j,k),aa,aw,ai)
      alpha_air(i,j,k)=aa; alpha_water(i,j,k)=aw; alpha_ice(i,j,k)=ai
      rho(i,j,k) = aa*rho_air_value + aw*rho_water_value + ai*rho_ice_value
      mu(i,j,k) = aa*mu_air_value + aw*mu_water_value + ai*mu_ice_value
      kappa(i,j,k) = aa*k_air_value + aw*k_water_value + ai*k_ice_value
      cp = aa*cp_air_value + aw*cp_water_value + ai*cp_ice_value
      rhocp(i,j,k) = rho(i,j,k)*cp
    end do; end do; end do
    call scalar_neumann_vertical(alpha_air)
    call scalar_neumann_vertical(alpha_water)
    call scalar_neumann_vertical(alpha_ice)
    call scalar_neumann_vertical(rho)
    call scalar_neumann_vertical(mu)
    call scalar_neumann_vertical(kappa)
    call scalar_neumann_vertical(rhocp)
  end subroutine update_properties

  subroutine update_temperature()
    integer :: i,j,k
    real(dp) :: adv,divu,qxr,qxl,qzr,qzl,qyt,qyb,cond,latent,visc
    real(dp) :: dux,duy,duz,dvx,dvy,dvz,dwx,dwy,dwz,divc
    real(dp) :: tiny

    tiny=1.0e-30_dp
    if (.not.work_arrays_initialized) call initialize_work_arrays()
    do k=1,kmax; do j=1,jmax; do i=1,imax
      call cell_velocity_at(i,j,k,u,v,w,wk_uc(i,j,k),wk_uyc(i,j,k),wk_uzc(i,j,k))
    end do; end do; end do
    call exchange_periodic(wk_uc); call exchange_periodic(wk_uyc); call exchange_periodic(wk_uzc)
    cell_velocity_cache_valid=.true.

    do k=1,kmax
      do j=1,jmax
        do i=1,imax
          adv = div_scalar_flux_at(i,j,k,temp_old,u,v,w) - temp_old(i,j,k)*div_velocity_at(i,j,k,u,v,w)

          qxr = 0.5_dp*(kappa(i,j,k)+kappa(i+1,j,k))*(temp_old(i+1,j,k)-temp_old(i,j,k))*dxi
          qxl = 0.5_dp*(kappa(i-1,j,k)+kappa(i,j,k))*(temp_old(i,j,k)-temp_old(i-1,j,k))*dxi
          qzr = 0.5_dp*(kappa(i,j,k)+kappa(i,j+1,k))*(temp_old(i,j+1,k)-temp_old(i,j,k))*dyi
          qzl = 0.5_dp*(kappa(i,j-1,k)+kappa(i,j,k))*(temp_old(i,j,k)-temp_old(i,j-1,k))*dyi
          if (k < kmax) then
            qyt = 0.5_dp*(kappa(i,j,k)+kappa(i,j,k+1))*(temp_old(i,j,k+1)-temp_old(i,j,k))*dzi
          else
            if (top_fixed_temperature_bc) then
              qyt = kappa(i,j,k)*(t_top_wall-temp_old(i,j,k))/(0.5_dp*dz)
            else
              qyt = 0.0_dp
            end if
          end if
          if (k == 1) then
            qyb = kappa(i,j,1)*(temp_old(i,j,1)-t_bottom_wall)/(0.5_dp*dz)
          else
            qyb = 0.5_dp*(kappa(i,j,k-1)+kappa(i,j,k))*(temp_old(i,j,k)-temp_old(i,j,k-1))*dzi
          end if
          cond = (qxr-qxl)*dxi + (qzr-qzl)*dyi + (qyt-qyb)*dzi

          dux=(wk_uc(i+1,j,k)-wk_uc(i-1,j,k))*0.5_dp*dxi
          duz=(wk_uc(i,j+1,k)-wk_uc(i,j-1,k))*0.5_dp*dyi
          dvx=(wk_uyc(i+1,j,k)-wk_uyc(i-1,j,k))*0.5_dp*dxi
          dvz=(wk_uyc(i,j+1,k)-wk_uyc(i,j-1,k))*0.5_dp*dyi
          dwx=(wk_uzc(i+1,j,k)-wk_uzc(i-1,j,k))*0.5_dp*dxi
          dwz=(wk_uzc(i,j+1,k)-wk_uzc(i,j-1,k))*0.5_dp*dyi
          if (k == 1) then
            duy=(wk_uc(i,j,2)-wk_uc(i,j,1))*dzi
            dvy=(wk_uyc(i,j,2)-wk_uyc(i,j,1))*dzi
            dwy=(wk_uzc(i,j,2)-wk_uzc(i,j,1))*dzi
          else if (k == kmax) then
            duy=(wk_uc(i,j,kmax)-wk_uc(i,j,kmax-1))*dzi
            dvy=(wk_uyc(i,j,kmax)-wk_uyc(i,j,kmax-1))*dzi
            dwy=(wk_uzc(i,j,kmax)-wk_uzc(i,j,kmax-1))*dzi
          else
            duy=(wk_uc(i,j,k+1)-wk_uc(i,j,k-1))*0.5_dp*dzi
            dvy=(wk_uyc(i,j,k+1)-wk_uyc(i,j,k-1))*0.5_dp*dzi
            dwy=(wk_uzc(i,j,k+1)-wk_uzc(i,j,k-1))*0.5_dp*dzi
          end if
          ! Physical components: ux=uc, uy=uyc, uz=uzc.
          divc=dux+dvy+dwz
          visc=mu(i,j,k)*(2.0_dp*dux*dux+2.0_dp*dvy*dvy+2.0_dp*dwz*dwz &
               +(duy+dvx)**2+(duz+dwx)**2+(dvz+dwy)**2-(2.0_dp/3.0_dp)*divc*divc)
          latent=latent_vol_value*ice_source(i,j,k)
          temp(i,j,k)=temp_old(i,j,k)+dt*(-adv+(cond+latent+visc)/max(rhocp(i,j,k),tiny))
        end do
      end do
    end do
    call scalar_neumann_vertical(temp)
  end subroutine update_temperature

end module mod_physics
