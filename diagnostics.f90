module mod_diagnostics
  use mpi
  use mod_cons
  use mod_var
  use mod_global
  use mod_operators
  use mod_rigid_body, only: last_U,last_Omega,last_C
  implicit none
  private
  public :: print_diagnostics, finite_check
contains

  subroutine print_diagnostics(step,pres)
    integer,intent(in)::step
    real(dp),intent(in)::pres
    integer::i,j,k
    real(dp)::ux,uy,uz,spd,aw,ai
    real(dp)::ice_loc,wat_loc,ice_g,wat_g,umax_loc,umax_g,sdiv_loc,sdiv_g,derr_loc,derr_g
    real(dp)::tmin_loc,tmax_loc,tmin_g,tmax_g,derr
    ice_loc=0;wat_loc=0;umax_loc=0;sdiv_loc=0;derr_loc=0
    tmin_loc=huge(1.0_dp);tmax_loc=-huge(1.0_dp)
    do k=1,kmax;do j=1,jmax;do i=1,imax
      ai=alpha_ice(i,j,k); aw=alpha_water(i,j,k)
      ice_loc=ice_loc+ai*dx*dy*dz*1.0e9_dp;wat_loc=wat_loc+aw*dx*dy*dz*1.0e9_dp
      call cell_velocity_at(i,j,k,u,v,w,ux,uy,uz);spd=sqrt(ux*ux+uy*uy+uz*uz);umax_loc=max(umax_loc,spd)
      sdiv_loc=max(sdiv_loc,abs(sdiv(i,j,k)))
      derr=div_velocity_at(i,j,k,u,v,w)-sdiv(i,j,k);derr_loc=max(derr_loc,abs(derr))
      tmin_loc=min(tmin_loc,temp(i,j,k));tmax_loc=max(tmax_loc,temp(i,j,k))
    end do;end do;end do
    call MPI_ALLREDUCE(ice_loc,ice_g,1,MPI_DOUBLE_PRECISION,MPI_SUM,comm_cart,error)
    call MPI_ALLREDUCE(wat_loc,wat_g,1,MPI_DOUBLE_PRECISION,MPI_SUM,comm_cart,error)
    call MPI_ALLREDUCE(umax_loc,umax_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    call MPI_ALLREDUCE(sdiv_loc,sdiv_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    call MPI_ALLREDUCE(derr_loc,derr_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    call MPI_ALLREDUCE(tmin_loc,tmin_g,1,MPI_DOUBLE_PRECISION,MPI_MIN,comm_cart,error)
    call MPI_ALLREDUCE(tmax_loc,tmax_g,1,MPI_DOUBLE_PRECISION,MPI_MAX,comm_cart,error)
    if(myid==0)then
      write(*,'(A,I8,A,ES11.4,A,F10.6,A,F10.6,A,ES10.3,A,2F10.3,A,ES10.3,A,ES10.3,A,ES10.3)') &
        'step=',step,' t=',real(step,dp)*dt,' ice_vol=',ice_g,' water_vol=',wat_g,' umax=',umax_g, &
        ' T=',tmin_g,tmax_g,' S=',sdiv_g,' diverr=',derr_g,' Pres=',pres
      if(enable_smooth_rigid_ice_projection)then
        write(*,'(A,3ES12.4,A,3ES12.4,A,3F10.5)')' rigid U=',last_U,' Omega=',last_Omega,' C(mm)=',last_C*1.0e3_dp
      end if
    end if
  end subroutine print_diagnostics

  subroutine finite_check(ok)
    logical,intent(out)::ok
    integer::i,j,k,loc,glob
    loc=1
    do k=1,kmax;do j=1,jmax;do i=1,imax
      if(.not.(isfinite(phi(i,j,k)).and.isfinite(c(i,j,k)).and.isfinite(temp(i,j,k)).and.isfinite(p(i,j,k)) &
           .and.isfinite(u(i,j,k)).and.isfinite(v(i,j,k)).and.isfinite(w(i,j,k))))loc=0
    end do;end do;end do
    call MPI_ALLREDUCE(loc,glob,1,MPI_INTEGER,MPI_MIN,comm_cart,error);ok=(glob==1)
  contains
    logical function isfinite(x)
      real(dp),intent(in)::x
      isfinite=(x==x .and. abs(x)<huge(x))
    end function isfinite
  end subroutine finite_check
end module mod_diagnostics
