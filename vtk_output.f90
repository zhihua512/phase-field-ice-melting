module mod_vtk_output
  use iso_fortran_env, only: real32
  use mpi
  use mod_cons
  use mod_var
  use mod_global
  use mod_operators
  implicit none
  private
  public :: save_vtk
contains

  subroutine gather_scalar(a,g)
    real(dp), dimension(0:i1,0:j1,0:k1), intent(in) :: a
    real(dp), allocatable, intent(out) :: g(:,:,:)
    real(dp), allocatable :: block(:,:,:),recvbuf(:,:,:,:)
    integer :: count,r,crd(2),i0,j0,ierr
    allocate(block(imax,jmax,kmax)); block=a(1:imax,1:jmax,1:kmax)
    count=imax*jmax*kmax
    if (myid==0) then
      allocate(recvbuf(imax,jmax,kmax,nproc)); allocate(g(itot,jtot,kmax))
    else
      allocate(recvbuf(1,1,1,1)); allocate(g(1,1,1))
    end if
    call MPI_GATHER(block,count,MPI_DOUBLE_PRECISION,recvbuf,count,MPI_DOUBLE_PRECISION,0,comm_cart,ierr)
    if (myid==0) then
      do r=0,nproc-1
        call MPI_CART_COORDS(comm_cart,r,2,crd,ierr)
        i0=crd(1)*imax; j0=crd(2)*jmax
        g(i0+1:i0+imax,j0+1:j0+jmax,1:kmax)=recvbuf(:,:,:,r+1)
      end do
    end if
    deallocate(block,recvbuf)
  end subroutine gather_scalar

  subroutine write_line(unitno,s)
    integer,intent(in)::unitno
    character(len=*),intent(in)::s
    write(unitno) trim(s)//new_line('a')
  end subroutine write_line

  subroutine write_scalar_payload(unitno,name,g)
    integer,intent(in)::unitno
    character(len=*),intent(in)::name
    real(dp),intent(in)::g(:,:,:)
    real(real32),allocatable::out(:)
    integer::i,j,k,n,idx
    character(len=128)::line
    n=itot*ktot*jtot;allocate(out(n));idx=0
    do j=1,jtot;do k=1,ktot;do i=1,itot
      idx=idx+1;out(idx)=real(g(i,j,k),real32)
    end do;end do;end do
    write(line,'(A,A,A)') 'SCALARS ',trim(name),' float 1'
    call write_line(unitno,line);call write_line(unitno,'LOOKUP_TABLE default')
    write(unitno) out; write(unitno) new_line('a');deallocate(out)
  end subroutine write_scalar_payload

  subroutine save_vtk(step)
    integer,intent(in)::step
    real(dp),allocatable::gr(:,:,:),gp(:,:,:),gphi(:,:,:),gc(:,:,:),gt(:,:,:)
    real(dp),allocatable::lcx(:,:,:),lcy(:,:,:),lcz(:,:,:),gx(:,:,:),gy(:,:,:),gz(:,:,:)
    real(real32),allocatable::vel(:,:)
    integer::i,j,k,idx,n,unitno
    character(len=256)::filename,line

    call gather_scalar(rho,gr);call gather_scalar(phi,gphi);call gather_scalar(c,gc)
    call gather_scalar(temp,gt);call gather_scalar(p,gp)

    allocate(lcx(0:i1,0:j1,0:k1),lcy(0:i1,0:j1,0:k1),lcz(0:i1,0:j1,0:k1));lcx=0;lcy=0;lcz=0
    do k=1,kmax;do j=1,jmax;do i=1,imax
      call cell_velocity_at(i,j,k,u,v,w,lcx(i,j,k),lcy(i,j,k),lcz(i,j,k))
    end do;end do;end do
    call gather_scalar(lcx,gx);call gather_scalar(lcy,gy);call gather_scalar(lcz,gz)
    deallocate(lcx,lcy,lcz)

    if(myid==0)then
      call execute_command_line('mkdir -p data')
      write(filename,'(A,I8.8,A)') 'data/state_',step,'.vtk'
      open(newunit=unitno,file=trim(filename),form='unformatted',access='stream',status='replace',convert='BIG_ENDIAN')
      call write_line(unitno,'# vtk DataFile Version 3.0')
      call write_line(unitno,'Wang three-phase melting 3D MPI output')
      call write_line(unitno,'BINARY');call write_line(unitno,'DATASET STRUCTURED_POINTS')
      write(line,'(A,3(1X,I0))') 'DIMENSIONS',itot,ktot,jtot;call write_line(unitno,line)
      write(line,'(A,3(1X,ES24.16))') 'ORIGIN',0.5_dp*dx,0.5_dp*dz,0.5_dp*dy;call write_line(unitno,line)
      write(line,'(A,3(1X,ES24.16))') 'SPACING',dx,dz,dy;call write_line(unitno,line)
      write(line,'(A,1X,I0)') 'POINT_DATA',itot*ktot*jtot;call write_line(unitno,line)
      call write_scalar_payload(unitno,'rho',gr);call write_scalar_payload(unitno,'phi',gphi)
      call write_scalar_payload(unitno,'c',gc);call write_scalar_payload(unitno,'T',gt);call write_scalar_payload(unitno,'p',gp)
      call write_line(unitno,'VECTORS velocity float')
      n=itot*ktot*jtot;allocate(vel(3,n));idx=0
      do j=1,jtot;do k=1,ktot;do i=1,itot
        idx=idx+1;vel(1,idx)=real(gx(i,j,k),real32);vel(2,idx)=real(gy(i,j,k),real32);vel(3,idx)=real(gz(i,j,k),real32)
      end do;end do;end do
      write(unitno)vel;write(unitno)new_line('a');deallocate(vel);close(unitno)
      deallocate(gr,gphi,gc,gt,gp,gx,gy,gz)
    else
      deallocate(gr,gphi,gc,gt,gp,gx,gy,gz)
    end if
  end subroutine save_vtk
end module mod_vtk_output
