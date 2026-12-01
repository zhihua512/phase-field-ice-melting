module mod_operators
  use mod_cons
  implicit none
  private
  public :: div_velocity_at, div_scalar_flux_at, cell_velocity_at, phase_fractions_at
contains

  pure real(dp) function div_velocity_at(i,j,k,uu,vv,ww) result(val)
    integer, intent(in) :: i,j,k
    real(dp), dimension(0:i1,0:j1,0:k1), intent(in) :: uu,vv,ww
    val = (uu(i,j,k)-uu(i-1,j,k))*dxi &
        + (vv(i,j,k)-vv(i,j-1,k))*dyi &
        + (ww(i,j,k)-ww(i,j,k-1))*dzi
  end function div_velocity_at

  pure real(dp) function div_scalar_flux_at(i,j,k,q,uu,vv,ww) result(val)
    integer, intent(in) :: i,j,k
    real(dp), dimension(0:i1,0:j1,0:k1), intent(in) :: q,uu,vv,ww
    real(dp) :: fxr,fxl,fzr,fzl,fyt,fyb

    fxr = uu(i,j,k)*0.5_dp*(q(i,j,k)+q(i+1,j,k))
    fxl = uu(i-1,j,k)*0.5_dp*(q(i-1,j,k)+q(i,j,k))

    fzr = vv(i,j,k)*0.5_dp*(q(i,j,k)+q(i,j+1,k))
    fzl = vv(i,j-1,k)*0.5_dp*(q(i,j-1,k)+q(i,j,k))

    if (k < kmax) then
      fyt = ww(i,j,k)*0.5_dp*(q(i,j,k)+q(i,j,k+1))
    else
      fyt = ww(i,j,k)*q(i,j,k)
    end if
    if (k == 1) then
      fyb = 0.0_dp
    else
      fyb = ww(i,j,k-1)*0.5_dp*(q(i,j,k-1)+q(i,j,k))
    end if

    val = (fxr-fxl)*dxi + (fzr-fzl)*dyi + (fyt-fyb)*dzi
  end function div_scalar_flux_at

  pure subroutine cell_velocity_at(i,j,k,uu,vv,ww,ux,uy,uz)
    integer, intent(in) :: i,j,k
    real(dp), dimension(0:i1,0:j1,0:k1), intent(in) :: uu,vv,ww
    real(dp), intent(out) :: ux,uy,uz
    ux = 0.5_dp*(uu(i-1,j,k)+uu(i,j,k))
    uy = 0.5_dp*(ww(i,j,k-1)+ww(i,j,k))
    uz = 0.5_dp*(vv(i,j-1,k)+vv(i,j,k))
  end subroutine cell_velocity_at

  pure subroutine phase_fractions_at(ph,cc,aa,aw,ai)
    real(dp), intent(in) :: ph,cc
    real(dp), intent(out) :: aa,aw,ai
    aa = min(1.0_dp,max(0.0_dp,0.5_dp*(1.0_dp-ph)))
    aw = min(1.0_dp,max(0.0_dp,0.5_dp*(1.0_dp+cc)*(1.0_dp+ph)))
    ai = min(1.0_dp,max(0.0_dp,-0.5_dp*cc*(1.0_dp+ph)))
  end subroutine phase_fractions_at

end module mod_operators
