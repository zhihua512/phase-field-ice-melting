module mod_phasefield
  use mod_cons
  use mod_var
  use mod_boundary
  use mod_operators
  implicit none
  private
  public :: update_ch, update_ac, compute_phase_sources, prescribed_contact_angle
  logical, save :: ch_mu_cache_initialized = .false.
contains

  real(dp) function prescribed_contact_angle(tval) result(theta_deg)
    real(dp), intent(in) :: tval
    real(dp) :: theta0, cos0, coseq, cost
    theta0 = contact_angle_initial_deg
    if (.not.enable_contact_angle_relaxation) then
      theta_deg = contact_angle_deg
    else
      cos0 = cos(theta0*pi/180.0_dp)
      coseq = cos(contact_angle_deg*pi/180.0_dp)
      cost = coseq + (cos0-coseq)*exp(-max(tval,0.0_dp)/contact_angle_relaxation_time)
      theta_deg = acos(max(-1.0_dp,min(1.0_dp,cost)))*180.0_dp/pi
    end if
  end function prescribed_contact_angle

  subroutine chemical_potential(phi_in,c_gate,theta_deg,mu_out)
    real(dp), dimension(0:i1,0:j1,0:k1), intent(in) :: phi_in,c_gate
    real(dp), dimension(0:i1,0:j1,0:k1), intent(out) :: mu_out
    real(dp), intent(in) :: theta_deg
    integer :: i,j,k
    real(dp) :: lapx,lapz,lapy,ph,gp,gate,dwall,pref

    pref = -3.0_dp*sigma_phi_value/(2.0_dp*sqrt(2.0_dp)*xi_phi_value)
    mu_out = 0.0_dp
    do k=1,kmax
      do j=1,jmax
        do i=1,imax
          ph = phi_in(i,j,k)
          lapx = (phi_in(i+1,j,k)-2.0_dp*ph+phi_in(i-1,j,k))/dx2
          lapz = (phi_in(i,j+1,k)-2.0_dp*ph+phi_in(i,j-1,k))/dy2
          if (k == 1) then
            if (wetting_only_liquid) then
              gate = min(1.0_dp,max(0.0_dp,1.0_dp+c_gate(i,j,1)))
            else
              gate = 1.0_dp
            end if
            dwall = -gate*cos(theta_deg*pi/180.0_dp)*(1.0_dp-ph*ph)/(sqrt(2.0_dp)*xi_phi_value)
            lapy = (phi_in(i,j,2)-ph)/dz2 - dwall/dz
          else if (k == kmax) then
            lapy = (phi_in(i,j,kmax-1)-ph)/dz2
          else
            lapy = (phi_in(i,j,k+1)-2.0_dp*ph+phi_in(i,j,k-1))/dz2
          end if
          gp = ph*(ph*ph-1.0_dp)
          mu_out(i,j,k) = pref*(xi_phi_value*xi_phi_value*(lapx+lapz+lapy)-gp)
        end do
      end do
    end do
    call scalar_neumann_vertical(mu_out)
  end subroutine chemical_potential

  subroutine refresh_mu_bottom(phi_in,c_gate,theta_deg,mu_inout)
    ! With curvature correction OFF, c and theta enter mu only at the bottom
    ! wetting boundary.  The bulk cached mu is already mu(phi^n), so only
    ! k=1 must be refreshed before lap(mu) is evaluated.
    real(dp), dimension(0:i1,0:j1,0:k1), intent(in) :: phi_in,c_gate
    real(dp), dimension(0:i1,0:j1,0:k1), intent(inout) :: mu_inout
    real(dp), intent(in) :: theta_deg
    integer :: i,j
    real(dp) :: lapx,lapz,lapy,ph,gp,gate,dwall,pref

    pref = -3.0_dp*sigma_phi_value/(2.0_dp*sqrt(2.0_dp)*xi_phi_value)
    do j=1,jmax
      do i=1,imax
        ph = phi_in(i,j,1)
        lapx = (phi_in(i+1,j,1)-2.0_dp*ph+phi_in(i-1,j,1))/dx2
        lapz = (phi_in(i,j+1,1)-2.0_dp*ph+phi_in(i,j-1,1))/dy2
        if (wetting_only_liquid) then
          gate = min(1.0_dp,max(0.0_dp,1.0_dp+c_gate(i,j,1)))
        else
          gate = 1.0_dp
        end if
        dwall = -gate*cos(theta_deg*pi/180.0_dp)*(1.0_dp-ph*ph)/(sqrt(2.0_dp)*xi_phi_value)
        lapy = (phi_in(i,j,2)-ph)/dz2 - dwall/dz
        gp = ph*(ph*ph-1.0_dp)
        mu_inout(i,j,1) = pref*(xi_phi_value*xi_phi_value*(lapx+lapz+lapy)-gp)
      end do
    end do
    call scalar_neumann_vertical(mu_inout)
  end subroutine refresh_mu_bottom

  subroutine update_ch(theta_deg)
    real(dp), intent(in) :: theta_deg
    integer :: i,j,k
    real(dp) :: lapmu,adv,divu,val

    if (.not.ch_mu_cache_initialized) then
      ! First step only: no previous mu(phi^n) exists yet.
      call chemical_potential(phi_old,c_old,theta_deg,mu_phi)
      ch_mu_cache_initialized = .true.
    else
      ! mu_phi already contains the previous step's returned mu(phi^n).
      ! Refresh only the wetting-dependent bottom layer for current c^n/theta^n.
      call refresh_mu_bottom(phi_old,c_old,theta_deg,mu_phi)
    end if

    do k=1,kmax
      do j=1,jmax
        do i=1,imax
          if (k == 1) then
            lapmu = (mu_phi(i+1,j,k)-2.0_dp*mu_phi(i,j,k)+mu_phi(i-1,j,k))/dx2 &
                  + (mu_phi(i,j+1,k)-2.0_dp*mu_phi(i,j,k)+mu_phi(i,j-1,k))/dy2 &
                  + (mu_phi(i,j,2)-mu_phi(i,j,1))/dz2
          else if (k == kmax) then
            lapmu = (mu_phi(i+1,j,k)-2.0_dp*mu_phi(i,j,k)+mu_phi(i-1,j,k))/dx2 &
                  + (mu_phi(i,j+1,k)-2.0_dp*mu_phi(i,j,k)+mu_phi(i,j-1,k))/dy2 &
                  + (mu_phi(i,j,kmax-1)-mu_phi(i,j,kmax))/dz2
          else
            lapmu = (mu_phi(i+1,j,k)-2.0_dp*mu_phi(i,j,k)+mu_phi(i-1,j,k))/dx2 &
                  + (mu_phi(i,j+1,k)-2.0_dp*mu_phi(i,j,k)+mu_phi(i,j-1,k))/dy2 &
                  + (mu_phi(i,j,k+1)-2.0_dp*mu_phi(i,j,k)+mu_phi(i,j,k-1))/dz2
          end if
          r_phi(i,j,k) = m_phi*lapmu
          if (enable_solid_gated_ch_diffusion) r_phi(i,j,k) = r_phi(i,j,k)*min(1.0_dp,max(0.0_dp,1.0_dp+c_old(i,j,k)))
          divu = div_velocity_at(i,j,k,u,v,w)
          adv = div_scalar_flux_at(i,j,k,phi_old,u,v,w)-phi_old(i,j,k)*divu
          val = phi_old(i,j,k) + dt*(-adv+r_phi(i,j,k))
          if (clip_phase_fields) val = min(1.0_dp,max(-1.0_dp,val))
          phi(i,j,k) = val
        end do
      end do
    end do
    call scalar_neumann_vertical(phi)

    ! Evaluate the new chemical potential using phi^(n+1) and c^n.
    call chemical_potential(phi,c_old,theta_deg,mu_phi)
  end subroutine update_ch

  pure real(dp) function h1(cc) result(vv)
    real(dp), intent(in) :: cc
    vv = 0.5_dp*(cc+1.0_dp)**2*cc**2
  end function h1

  pure real(dp) function h1p(cc) result(vv)
    real(dp), intent(in) :: cc
    vv = cc*(cc+1.0_dp)*(2.0_dp*cc+1.0_dp)
  end function h1p

  pure real(dp) function h2p(cc) result(vv)
    real(dp), intent(in) :: cc
    vv = 30.0_dp*h1(cc)
  end function h2p

  pure real(dp) function fprime(cc,tt) result(vv)
    real(dp), intent(in) :: cc,tt
    vv = h1p(cc) + (latent_vol_value/w_a)*((t_melt-tt)/t_melt)*h2p(cc)
  end function fprime

  subroutine update_ac()
    integer :: i,j,k
    real(dp) :: lapc,adv,val

    do k=1,kmax
      do j=1,jmax
        do i=1,imax
          if (k == 1) then
            lapc = (c_old(i+1,j,k)-2.0_dp*c_old(i,j,k)+c_old(i-1,j,k))/dx2 &
                 + (c_old(i,j+1,k)-2.0_dp*c_old(i,j,k)+c_old(i,j-1,k))/dy2 &
                 + (c_old(i,j,2)-c_old(i,j,1))/dz2
          else if (k == kmax) then
            lapc = (c_old(i+1,j,k)-2.0_dp*c_old(i,j,k)+c_old(i-1,j,k))/dx2 &
                 + (c_old(i,j+1,k)-2.0_dp*c_old(i,j,k)+c_old(i,j-1,k))/dy2 &
                 + (c_old(i,j,kmax-1)-c_old(i,j,kmax))/dz2
          else
            lapc = (c_old(i+1,j,k)-2.0_dp*c_old(i,j,k)+c_old(i-1,j,k))/dx2 &
                 + (c_old(i,j+1,k)-2.0_dp*c_old(i,j,k)+c_old(i,j-1,k))/dy2 &
                 + (c_old(i,j,k+1)-2.0_dp*c_old(i,j,k)+c_old(i,j,k-1))/dz2
          end if
          r_c(i,j,k) = m_c*(xi_c_value*xi_c_value*lapc-fprime(c_old(i,j,k),temp_old(i,j,k)))
          adv = div_scalar_flux_at(i,j,k,c_old,u,v,w)
          val = c_old(i,j,k)+dt*(-adv+r_c(i,j,k))
          if (clip_phase_fields) val = min(0.0_dp,max(-1.0_dp,val))
          c(i,j,k)=val
        end do
      end do
    end do
    call scalar_neumann_vertical(c)
  end subroutine update_ac

  subroutine compute_phase_sources()
    integer :: i,j,k
    real(dp) :: beta,comb
    ice_source = 0.0_dp; sdiv = 0.0_dp
    do k=1,kmax; do j=1,jmax; do i=1,imax
      beta = 0.5_dp*(1.0_dp+phi(i,j,k))
      comb = beta*r_c(i,j,k)+0.5_dp*c(i,j,k)*r_phi(i,j,k)
      ice_source(i,j,k) = -comb
      sdiv(i,j,k) = comb*(rho_ice_value/rho_water_value-1.0_dp)
    end do; end do; end do
    call scalar_neumann_vertical(ice_source)
    call scalar_neumann_vertical(sdiv)
  end subroutine compute_phase_sources

end module mod_phasefield
