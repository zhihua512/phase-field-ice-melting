module mod_global
  use mpi
  use mod_cons
  implicit none

  integer :: myid, nproc, error
  integer :: xhalo, yhalo, comm_cart
  integer :: right, front, left, back
  integer, dimension(2) :: coords
  integer :: status(MPI_STATUS_SIZE)
  logical :: periods(3)

end module mod_global


module mod_parallel

  use mpi

  use decomp_2d, only: &
       decomp_2d_init, &
       decomp_2d_finalize, &
       nrank, &
       zstart, &
       DECOMP_2D_COMM_CART_Z

  use mod_cons
  use mod_global

  implicit none

  private
  public :: initmpi, finalizempi

contains


  subroutine initmpi()

    integer :: dtype_err

    call MPI_INIT(error)

    call MPI_COMM_SIZE(MPI_COMM_WORLD, nproc, error)

    if (nproc /= number_of_processors) then

      call MPI_COMM_RANK(MPI_COMM_WORLD, myid, error)

      if (myid == 0) then
        write(*,*) 'ERROR: mpirun ranks = ', nproc, &
                   ' but dims product = ', number_of_processors
        write(*,*) 'Edit dims in constants.f90, then rebuild.'
      end if

      call MPI_ABORT(MPI_COMM_WORLD, 91, error)

    end if


    periods = (/.true., .true., .false./)

    call decomp_2d_init( &
         itot, &
         jtot, &
         ktot, &
         dims(1), &
         dims(2), &
         periods)


    myid = nrank


    coords(1) = (zstart(1)-1) * dims(1) / itot
    coords(2) = (zstart(2)-1) * dims(2) / jtot

    comm_cart = DECOMP_2D_COMM_CART_Z


    call MPI_CART_SHIFT( &
         comm_cart, &
         0, &
         1, &
         left, &
         right, &
         error)


    call MPI_CART_SHIFT( &
         comm_cart, &
         1, &
         1, &
         front, &
         back, &
         error)


    call MPI_TYPE_VECTOR( &
         (j1+1)*(k1+1), &
         1, &
         (i1+1), &
         MPI_DOUBLE_PRECISION, &
         xhalo, &
         dtype_err)

    call MPI_TYPE_COMMIT(xhalo, dtype_err)


    call MPI_TYPE_VECTOR( &
         (k1+1), &
         (i1+1), &
         (i1+1)*(j1+1), &
         MPI_DOUBLE_PRECISION, &
         yhalo, &
         dtype_err)

    call MPI_TYPE_COMMIT(yhalo, dtype_err)


  end subroutine initmpi



  subroutine finalizempi()

    integer :: ierr2

    call MPI_TYPE_FREE(xhalo, ierr2)
    call MPI_TYPE_FREE(yhalo, ierr2)

    call decomp_2d_finalize

    call MPI_FINALIZE(ierr2)

  end subroutine finalizempi


end module mod_parallel
