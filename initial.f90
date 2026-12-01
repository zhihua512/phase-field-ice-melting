module mod_initial
  use mod_cons
  use mod_var
  use mod_global
  use mod_boundary
  implicit none
  private
  public :: initialize_fields
contains

  pure real(dp) function profile_radius(yq) result(rr)
    real(dp), intent(in) :: yq
    integer :: n
    real(dp) :: t

    if (yq <= profile_y(1)) then
      rr = profile_r(1)
      return
    else if (yq >= profile_y(n_profile_nodes)) then
      rr = 0.0_dp
      return
    end if

    do n=1,n_profile_nodes-1
      if (yq <= profile_y(n+1)) then
        t = (yq-profile_y(n))/(profile_y(n+1)-profile_y(n))
        rr = (1.0_dp-t)*profile_r(n) + t*profile_r(n+1)
        return
      end if
    end do
    rr = 0.0_dp
  end function profile_radius

  pure real(dp) function profile_signed_distance(yq,rq) result(ds)
    ! Signed Euclidean distance in the meridional (y,r) plane to the measured
    ! piecewise-linear profile. Positive is inside the experimental ice body.
    real(dp), intent(in) :: yq,rq
    integer :: n
    real(dp) :: ay,ar,by,br,vy,vr,wy,wr,t,den,dy0,dr0,d2,dmin,rwall
    logical :: inside

    dmin = huge(1.0_dp)
    do n=1,n_profile_nodes-1
      ay=profile_y(n);   ar=profile_r(n)
      by=profile_y(n+1); br=profile_r(n+1)
      vy=by-ay; vr=br-ar
      wy=yq-ay; wr=rq-ar
      den=vy*vy+vr*vr
      if (den > 0.0_dp) then
        t=max(0.0_dp,min(1.0_dp,(wy*vy+wr*vr)/den))
      else
        t=0.0_dp
      end if
      dy0=yq-(ay+t*vy)
      dr0=rq-(ar+t*vr)
      d2=dy0*dy0+dr0*dr0
      dmin=min(dmin,d2)
    end do

    if (yq >= profile_y(1) .and. yq <= profile_y(n_profile_nodes)) then
      rwall=profile_radius(yq)
      inside=(rq <= rwall)
    else
      inside=.false.
    end if

    ds=sqrt(max(dmin,0.0_dp))
    if (.not.inside) ds=-ds
  end function profile_signed_distance

  subroutine initialize_fields()
    integer :: i,j,k,ig,jg
    real(dp) :: xx,yy,zz,rx,rz,radial,dgas,aa

    phi = 0.0_dp; c = 0.0_dp; temp = 0.0_dp; p = 0.0_dp
    p_older = 0.0_dp; phat = 0.0_dp; prhs = 0.0_dp
    rho = 0.0_dp; rho_old = 0.0_dp; mu = 0.0_dp; kappa = 0.0_dp; rhocp = 0.0_dp
    alpha_air = 0.0_dp; alpha_water = 0.0_dp; alpha_ice = 0.0_dp
    mu_phi = 0.0_dp; r_phi = 0.0_dp; r_c = 0.0_dp
    ice_source = 0.0_dp; sdiv = 0.0_dp
    u = 0.0_dp; v = 0.0_dp; w = 0.0_dp
    ustar = 0.0_dp; vstar = 0.0_dp; wstar = 0.0_dp

    ! Three-cell liquid seed for melting initiation.  It REPLACES the ice in the
    ! lowest three physical-y cells of the measured droplet; it does not add material or
    ! change the experimental outer profile.  With the present grid dz=80 um,
    ! the liquid-water seed is 3*dz = 0.24 mm thick.

    do k=1,kmax
      yy = (real(k,dp)-0.5_dp)*dz
      do j=1,jmax
        jg = coords(2)*jmax + j
        zz = (real(jg,dp)-0.5_dp)*dy
        rz = modulo(zz-droplet_zc+0.5_dp*lz_periodic,lz_periodic)-0.5_dp*lz_periodic
        do i=1,imax
          ig = coords(1)*imax + i
          xx = (real(ig,dp)-0.5_dp)*dx
          rx = modulo(xx-droplet_xc+0.5_dp*lx,lx)-0.5_dp*lx
          radial = sqrt(rx*rx+rz*rz)

          ! True 3-D experimental geometry: revolve the measured r(y) profile
          ! around the vertical axis. PROFILE_SIGNED_DISTANCE keeps the diffuse
          ! interface thickness approximately isotropic even along the pointed tip.
          dgas = profile_signed_distance(yy,radial)
          phi(i,j,k) = tanh(dgas/(sqrt(2.0_dp)*xi_phi_value))
          phi(i,j,k) = min(1.0_dp,max(-1.0_dp,phi(i,j,k)))

          ! Phase state inside the experimental body:
          !   lowest three y-cells (0 < y <= 3*dz): liquid water seed, c=0
          !   all remaining material:                 solid ice, c=-1
          ! Outside the body c is immaterial because phi=-1; use c=0 there.
          if (dgas >= 0.0_dp) then
            if (yy <= 3.0_dp*dz) then
              c(i,j,k) = 0.0_dp
            else
              c(i,j,k) = -1.0_dp
            end if
          else
            c(i,j,k) = 0.0_dp
          end if

          ! Experimental initial temperatures:
          !   three-cell liquid seed: Tm (0 C)
          !   remaining ice:        -30 C
          !   ambient air:          +30 C
          aa = min(1.0_dp,max(0.0_dp,0.5_dp*(1.0_dp-phi(i,j,k))))
          temp(i,j,k) = (1.0_dp-aa)*t_ice_initial + aa*t_hot_initial
          if (dgas >= 0.0_dp .and. yy <= 3.0_dp*dz) temp(i,j,k) = t_melt
        end do
      end do
    end do

    call scalar_neumann_vertical(phi)
    call scalar_neumann_vertical(c)
    call scalar_neumann_vertical(temp)
    call pressure_boundary(p)
    call pressure_boundary(p_older)
    call apply_velocity_bc(u,v,w,.false.)
  end subroutine initialize_fields

end module mod_initial
