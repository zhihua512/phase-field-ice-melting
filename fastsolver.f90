module mod_solver
  use mod_cons
  use mod_var
  use decomp_2d
  implicit none
  private
  public :: solver2d

  real(dp), allocatable, save :: py_work(:,:,:), px_work(:,:,:)
  logical, save :: solver_workspace_initialized = .false.

contains

  subroutine ensure_solver_workspace()
    if (solver_workspace_initialized) return
    allocate(py_work(itot/dims(1),jtot,ktot/dims(2)))
    allocate(px_work(itot,jtot/dims(1),ktot/dims(2)))
    solver_workspace_initialized = .true.
  end subroutine ensure_solver_workspace

  subroutine solver2d(pz,tri0_l,tri0_m,tri0_r)
    real(dp), intent(inout), dimension(1:,1:,1:) :: pz
    real(dp), intent(in), dimension(1:kmax) :: tri0_l,tri0_m,tri0_r
    real(dp) :: di(itot),dj(jtot)
    integer :: i,j,k

    call ensure_solver_workspace()

    ! The production pressure path uses tri2 for both the first and second
    ! projection.  Its time-independent Thomas coefficients were cached in
    ! initsolver(); no matrix elimination coefficients are recomputed here.
    if (.not.thomas_cache_initialized) then
      write(*,*) 'ERROR: Thomas cache not initialized before solver2d'
      stop 91
    end if

    call transpose_z_to_y(pz,py_work)
    call transpose_y_to_x(py_work,px_work)
    do k=1,xsize(3); do j=1,xsize(2)
      call vrfftf(1,itot,px_work(1:itot,j,k),di,1,wi)
    end do; end do
    call transpose_x_to_y(px_work,py_work)
    do k=1,ysize(3); do i=1,ysize(1)
      call vrfftf(1,jtot,py_work(i,1:jtot,k),dj,1,wj)
    end do; end do
    call transpose_y_to_z(py_work,pz)

    ! Forward elimination using precomputed inverse pivots and c-primes.
    do j=1,jmax; do i=1,imax
      pz(i,j,1)=pz(i,j,1)*thomas_inv_cache(i,j,1)
    end do; end do

    do k=2,kmax-1
      do j=1,jmax; do i=1,imax
        pz(i,j,k)=(pz(i,j,k)-tri0_l(k)*pz(i,j,k-1))*thomas_inv_cache(i,j,k)
      end do; end do
    end do

    do j=1,jmax; do i=1,imax
      if (thomas_inv_cache(i,j,kmax) /= 0.0_dp) then
        pz(i,j,kmax)=(pz(i,j,kmax)-tri0_l(kmax)*pz(i,j,kmax-1))*thomas_inv_cache(i,j,kmax)
      else
        pz(i,j,kmax)=0.0_dp
      end if
    end do; end do

    do k=kmax-1,1,-1
      do j=1,jmax; do i=1,imax
        pz(i,j,k)=pz(i,j,k)-thomas_d_cache(i,j,k)*pz(i,j,k+1)
      end do; end do
    end do

    call transpose_z_to_y(pz,py_work)
    do k=1,ysize(3); do i=1,ysize(1)
      call vrfftb(1,jtot,py_work(i,1:jtot,k),dj,1,wj)
    end do; end do
    call transpose_y_to_x(py_work,px_work)
    do k=1,xsize(3); do j=1,xsize(2)
      call vrfftb(1,itot,px_work(1:itot,j,k),di,1,wi)
    end do; end do
    call transpose_x_to_y(px_work,py_work)
    call transpose_y_to_z(py_work,pz)
  end subroutine solver2d
end module mod_solver
