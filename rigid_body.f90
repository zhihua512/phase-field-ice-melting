module mod_rigid_body
  use mpi
  use mod_cons
  use mod_var
  use mod_global
  use mod_boundary
  use mod_operators
  implicit none
  private
  public :: rigid_projection, last_U, last_Omega, last_C
  real(dp), dimension(3) :: last_U=0.0_dp,last_Omega=0.0_dp,last_C=0.0_dp
contains

  subroutine solve3(A,b,x)
    real(dp), intent(in) :: A(3,3),b(3)
    real(dp), intent(out) :: x(3)
    real(dp) :: det,invA(3,3)
    det=A(1,1)*(A(2,2)*A(3,3)-A(2,3)*A(3,2)) &
       -A(1,2)*(A(2,1)*A(3,3)-A(2,3)*A(3,1)) &
       +A(1,3)*(A(2,1)*A(3,2)-A(2,2)*A(3,1))
    if (abs(det)<1.0e-30_dp) then
      x=0.0_dp; return
    end if
    invA(1,1)=(A(2,2)*A(3,3)-A(2,3)*A(3,2))/det
    invA(1,2)=(A(1,3)*A(3,2)-A(1,2)*A(3,3))/det
    invA(1,3)=(A(1,2)*A(2,3)-A(1,3)*A(2,2))/det
    invA(2,1)=(A(2,3)*A(3,1)-A(2,1)*A(3,3))/det
    invA(2,2)=(A(1,1)*A(3,3)-A(1,3)*A(3,1))/det
    invA(2,3)=(A(1,3)*A(2,1)-A(1,1)*A(2,3))/det
    invA(3,1)=(A(2,1)*A(3,2)-A(2,2)*A(3,1))/det
    invA(3,2)=(A(1,2)*A(3,1)-A(1,1)*A(3,2))/det
    invA(3,3)=(A(1,1)*A(2,2)-A(1,2)*A(2,1))/det
    x=matmul(invA,b)
  end subroutine solve3

  subroutine rigid_projection()
    real(dp) :: loc(7),glob(7),loc2(9),glob2(9),mass,xx,yy,zz,ux,uy,uz,wt
    real(dp) :: xc,yc,zc,Uvec(3),Om(3),bvec(3),A(3,3),rx,ry,rz,dux,duy,duz,af,wf,ur
    integer :: i,j,k,ig,jg

    if (.not.work_arrays_initialized) call initialize_work_arrays()

    ! alpha_ice was already computed in update_properties(); do not rebuild it here.
    ! The pressure correction changed face velocities, so refresh cell-centred velocity once
    ! and reuse it in both rigid-body moment integrations.
    do k=1,kmax; do j=1,jmax; do i=1,imax
      call cell_velocity_at(i,j,k,u,v,w,wk_uc(i,j,k),wk_uyc(i,j,k),wk_uzc(i,j,k))
    end do; end do; end do
    cell_velocity_cache_valid=.true.

    loc=0.0_dp
    do k=1,kmax
      yy=(real(k,dp)-0.5_dp)*dz
      do j=1,jmax
        jg=coords(2)*jmax+j; zz=(real(jg,dp)-0.5_dp)*dy
        do i=1,imax
          ig=coords(1)*imax+i; xx=(real(ig,dp)-0.5_dp)*dx
          wt=rho_ice_value*alpha_ice(i,j,k)**rigid_weight_power
          ux=wk_uc(i,j,k); uy=wk_uyc(i,j,k); uz=wk_uzc(i,j,k)
          loc(1)=loc(1)+wt; loc(2)=loc(2)+wt*xx; loc(3)=loc(3)+wt*yy; loc(4)=loc(4)+wt*zz
          loc(5)=loc(5)+wt*ux; loc(6)=loc(6)+wt*uy; loc(7)=loc(7)+wt*uz
        end do
      end do
    end do
    call MPI_ALLREDUCE(loc,glob,7,MPI_DOUBLE_PRECISION,MPI_SUM,comm_cart,error)
    mass=glob(1)
    if (mass<=1.0e-20_dp) then
      last_U=0.0_dp;last_Omega=0.0_dp;last_C=(/0.5_dp*lx,0.0_dp,0.5_dp*lz_periodic/)
      return
    end if
    xc=glob(2)/mass;yc=glob(3)/mass;zc=glob(4)/mass

    ! Compute the weighted translational velocity in all three directions.
    Uvec = glob(5:7)/mass
    ! Suppress horizontal translation only when explicitly disabled.
    if (.not. enable_horizontal_translation) then
      Uvec(1) = 0.0_dp
      Uvec(3) = 0.0_dp
    end if

    loc2=0.0_dp
    do k=1,kmax
      yy=(real(k,dp)-0.5_dp)*dz
      do j=1,jmax
        jg=coords(2)*jmax+j; zz=(real(jg,dp)-0.5_dp)*dy
        do i=1,imax
          ig=coords(1)*imax+i; xx=(real(ig,dp)-0.5_dp)*dx
          wt=rho_ice_value*alpha_ice(i,j,k)**rigid_weight_power
          ux=wk_uc(i,j,k); uy=wk_uyc(i,j,k); uz=wk_uzc(i,j,k)
          rx=modulo(xx-xc+0.5_dp*lx,lx)-0.5_dp*lx
          ry=yy-yc
          rz=modulo(zz-zc+0.5_dp*lz_periodic,lz_periodic)-0.5_dp*lz_periodic
          dux=ux-Uvec(1);duy=uy-Uvec(2);duz=uz-Uvec(3)
          loc2(1)=loc2(1)+wt*(ry*duz-rz*duy)
          loc2(2)=loc2(2)+wt*(rz*dux-rx*duz)
          loc2(3)=loc2(3)+wt*(rx*duy-ry*dux)
          loc2(4)=loc2(4)+wt*(ry*ry+rz*rz)
          loc2(5)=loc2(5)+wt*(rx*rx+rz*rz)
          loc2(6)=loc2(6)+wt*(rx*rx+ry*ry)
          loc2(7)=loc2(7)-wt*rx*ry
          loc2(8)=loc2(8)-wt*rx*rz
          loc2(9)=loc2(9)-wt*ry*rz
        end do
      end do
    end do
    call MPI_ALLREDUCE(loc2,glob2,9,MPI_DOUBLE_PRECISION,MPI_SUM,comm_cart,error)
    bvec=glob2(1:3)
    A=0.0_dp
    A(1,1)=glob2(4);A(2,2)=glob2(5);A(3,3)=glob2(6)
    A(1,2)=glob2(7);A(2,1)=A(1,2);A(1,3)=glob2(8);A(3,1)=A(1,3);A(2,3)=glob2(9);A(3,2)=A(2,3)
    call solve3(A,bvec,Om)

    ! Apply the prescribed rotational constraint.
    if (.not. enable_ice_rotation) Om = 0.0_dp

    ! Physical x faces (u).
    do k=1,kmax
      yy=(real(k,dp)-0.5_dp)*dz; ry=yy-yc
      do j=1,jmax
        jg=coords(2)*jmax+j; zz=(real(jg,dp)-0.5_dp)*dy
        rz=modulo(zz-zc+0.5_dp*lz_periodic,lz_periodic)-0.5_dp*lz_periodic
        do i=1,imax
          ig=coords(1)*imax+i; xx=real(ig,dp)*dx
          rx=modulo(xx-xc+0.5_dp*lx,lx)-0.5_dp*lx
          af=0.5_dp*(alpha_ice(i,j,k)+alpha_ice(i+1,j,k));wf=af**rigid_weight_power
          ur=Uvec(1)+Om(2)*rz-Om(3)*ry
          u(i,j,k)=(1.0_dp-wf)*u(i,j,k)+wf*ur
        end do
      end do
    end do

    ! Physical z faces (v).
    do k=1,kmax
      yy=(real(k,dp)-0.5_dp)*dz;ry=yy-yc
      do j=1,jmax
        jg=coords(2)*jmax+j;zz=real(jg,dp)*dy
        rz=modulo(zz-zc+0.5_dp*lz_periodic,lz_periodic)-0.5_dp*lz_periodic
        do i=1,imax
          ig=coords(1)*imax+i;xx=(real(ig,dp)-0.5_dp)*dx
          rx=modulo(xx-xc+0.5_dp*lx,lx)-0.5_dp*lx
          af=0.5_dp*(alpha_ice(i,j,k)+alpha_ice(i,j+1,k));wf=af**rigid_weight_power
          ur=Uvec(3)+Om(1)*ry-Om(2)*rx
          v(i,j,k)=(1.0_dp-wf)*v(i,j,k)+wf*ur
        end do
      end do
    end do

    ! Keep the bottom wall impermeable during the rigid-body update.
    w(:,:,0)=0.0_dp
    do k=1,kmax
      yy=real(k,dp)*dz;ry=yy-yc
      do j=1,jmax
        jg=coords(2)*jmax+j;zz=(real(jg,dp)-0.5_dp)*dy
        rz=modulo(zz-zc+0.5_dp*lz_periodic,lz_periodic)-0.5_dp*lz_periodic
        do i=1,imax
          ig=coords(1)*imax+i;xx=(real(ig,dp)-0.5_dp)*dx
          rx=modulo(xx-xc+0.5_dp*lx,lx)-0.5_dp*lx
          if (k==kmax) then
            af=alpha_ice(i,j,kmax)
          else
            af=0.5_dp*(alpha_ice(i,j,k)+alpha_ice(i,j,k+1))
          end if
          wf=af**rigid_weight_power
          ur=Uvec(2)+Om(3)*rx-Om(1)*rz
          w(i,j,k)=(1.0_dp-wf)*w(i,j,k)+wf*ur
        end do
      end do
    end do

    call exchange_periodic(u);call exchange_periodic(v);call exchange_periodic(w)
    cell_velocity_cache_valid=.false.
    last_U=Uvec;last_Omega=Om;last_C=(/xc,yc,zc/)
  end subroutine rigid_projection

end module mod_rigid_body
