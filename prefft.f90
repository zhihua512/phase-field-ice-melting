module mod_prefft
  use mod_var
  use mod_cons
  use decomp_2d
  implicit none
  private
  public :: init_tri,initsolver
contains

  subroutine init_tri()
    integer :: k
    do k=1,kmax
      tri1_l(k)=dzi*dzi; tri2_l(k)=dzi*dzi
      tri1_r(k)=dzi*dzi; tri2_r(k)=dzi*dzi
      tri1_m(k)=-(tri1_l(k)+tri1_r(k))
      tri2_m(k)=-(tri2_l(k)+tri2_r(k))
    end do
    ! tri1: Neumann/Neumann.
    tri1_m(1)=tri1_m(1)+tri1_l(1); tri1_l(1)=0.0_dp
    tri1_m(kmax)=tri1_m(kmax)+tri1_r(kmax); tri1_r(kmax)=0.0_dp
    ! tri2: bottom Neumann, zero top ghost pressure.
    tri2_m(1)=tri2_m(1)+tri2_l(1); tri2_l(1)=0.0_dp
    tri2_r(kmax)=0.0_dp
  end subroutine init_tri

  subroutine initsolver()
    integer :: i,j,iv,jv
    real(dp) :: xrt(itot),yrt(jtot)
    call vrffti(itot,wi)
    call vrffti(jtot,wj)
    do i=3,itot,2
      xrt(i-1)=-4.0_dp*dxi*dxi*sin(real(i-1,dp)*pi/(2.0_dp*real(itot,dp)))**2
      xrt(i)=xrt(i-1)
    end do
    xrt(1)=0.0_dp
    if (mod(itot,2)==0) xrt(itot)=-4.0_dp*dxi*dxi
    do j=3,jtot,2
      yrt(j-1)=-4.0_dp*dyi*dyi*sin(real(j-1,dp)*pi/(2.0_dp*real(jtot,dp)))**2
      yrt(j)=yrt(j-1)
    end do
    yrt(1)=0.0_dp
    if (mod(jtot,2)==0) yrt(jtot)=-4.0_dp*dyi*dyi
    do j=1,jmax
      jv=j+zstart(2)-1
      do i=1,imax
        iv=i+zstart(1)-1
        xyrt(i,j)=xrt(iv)+yrt(jv)
      end do
    end do

    ! Precompute the complete Thomas forward-elimination coefficients for
    ! the active tri2 operator.  The matrix is fixed for the whole run.
    call init_thomas_cache()
  end subroutine initsolver

  subroutine init_thomas_cache()
    integer :: i,j,k
    real(dp) :: denom

    do j=1,jmax
      do i=1,imax
        denom = tri2_m(1) + xyrt(i,j)
        thomas_inv_cache(i,j,1) = 1.0_dp/denom
        thomas_d_cache(i,j,1) = tri2_r(1)*thomas_inv_cache(i,j,1)

        do k=2,kmax-1
          denom = tri2_m(k) + xyrt(i,j) - tri2_l(k)*thomas_d_cache(i,j,k-1)
          thomas_inv_cache(i,j,k) = 1.0_dp/denom
          thomas_d_cache(i,j,k) = tri2_r(k)*thomas_inv_cache(i,j,k)
        end do

        denom = tri2_m(kmax) + xyrt(i,j) - tri2_l(kmax)*thomas_d_cache(i,j,kmax-1)
        if (abs(denom) > 1.0e-300_dp) then
          thomas_inv_cache(i,j,kmax) = 1.0_dp/denom
        else
          thomas_inv_cache(i,j,kmax) = 0.0_dp
        end if
        thomas_d_cache(i,j,kmax) = 0.0_dp
      end do
    end do
    thomas_cache_initialized = .true.
  end subroutine init_thomas_cache
end module mod_prefft
