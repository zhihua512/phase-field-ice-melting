module mod_boundary
  use mpi
  use mod_cons
  use mod_global
  implicit none
  private
  public :: exchange_periodic, scalar_neumann_vertical, pressure_boundary, apply_velocity_bc
contains

  subroutine exchange_periodic(a)
    real(dp), dimension(0:i1,0:j1,0:k1), intent(inout) :: a

    call MPI_SENDRECV(a(1,0,0),1,xhalo,left,101, &
                      a(i1,0,0),1,xhalo,right,101,comm_cart,status,error)
    call MPI_SENDRECV(a(imax,0,0),1,xhalo,right,102, &
                      a(0,0,0),1,xhalo,left,102,comm_cart,status,error)

    call MPI_SENDRECV(a(0,1,0),1,yhalo,front,201, &
                      a(0,j1,0),1,yhalo,back,201,comm_cart,status,error)
    call MPI_SENDRECV(a(0,jmax,0),1,yhalo,back,202, &
                      a(0,0,0),1,yhalo,front,202,comm_cart,status,error)
  end subroutine exchange_periodic

  subroutine scalar_neumann_vertical(a)
    real(dp), dimension(0:i1,0:j1,0:k1), intent(inout) :: a
    call exchange_periodic(a)
    a(:,:,0) = a(:,:,1)
    a(:,:,k1) = a(:,:,kmax)
  end subroutine scalar_neumann_vertical

  subroutine pressure_boundary(a)
    real(dp), dimension(0:i1,0:j1,0:k1), intent(inout) :: a
    call exchange_periodic(a)
    a(:,:,0) = a(:,:,1)     ! bottom Neumann
    a(:,:,k1) = 0.0_dp      ! top pressure ghost
  end subroutine pressure_boundary

  subroutine apply_velocity_bc(uu,vv,ww,preserve_top_normal)
    real(dp), dimension(0:i1,0:j1,0:k1), intent(inout) :: uu,vv,ww
    logical, intent(in), optional :: preserve_top_normal
    logical :: keep_top

    keep_top = .false.
    if (present(preserve_top_normal)) keep_top = preserve_top_normal

    call exchange_periodic(uu)
    call exchange_periodic(vv)
    call exchange_periodic(ww)

    ! Storage k is physical vertical y.  ww is the normal velocity.
    ww(:,:,0) = 0.0_dp

    ! Zero normal gradient for the top tangential velocities.
    uu(:,:,kmax) = uu(:,:,kmax-1)
    vv(:,:,kmax) = vv(:,:,kmax-1)
    if (.not.keep_top) ww(:,:,kmax) = ww(:,:,kmax-1)

    ! Vertical ghost values.
    uu(:,:,0) = uu(:,:,1)
    vv(:,:,0) = vv(:,:,1)
    uu(:,:,k1) = uu(:,:,kmax)
    vv(:,:,k1) = vv(:,:,kmax)
    ww(:,:,k1) = ww(:,:,kmax)

    call exchange_periodic(uu)
    call exchange_periodic(vv)
    call exchange_periodic(ww)
  end subroutine apply_velocity_bc

end module mod_boundary
