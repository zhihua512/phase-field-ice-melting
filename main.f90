program phase_field_melting
  use mpi
  use mod_cons
  use mod_var
  use mod_global
  use mod_parallel
  use mod_boundary
  use mod_initial
  use mod_phasefield
  use mod_physics
  use mod_momentum
  use mod_prefft
  use mod_pressure
  use mod_rigid_body
  use mod_vtk_output
  use mod_diagnostics
  implicit none
  integer::step
  real(dp)::theta,pres,div_before_rigid,div_after_rigid
  real(dp)::wall_start,wall_end,wall_elapsed
  logical::ok

  call initmpi()
  call read_runtime_settings()
  call initialize_work_arrays()
  call init_tri();call initsolver()
  call initialize_fields()
  call update_properties()
  rho_old=rho
  time_now=0.0_dp

  if(myid==0)then
    write(*,*)'3-D experimental ice-drop melting case (measured revolved profile)'
    write(*,*)'physical grid Nx,Ny,Nz = ',itot,ktot,jtot
    write(*,*)'storage map i=x, j=z, k=y; rigid-body projection=',enable_smooth_rigid_ice_projection
    write(*,*)'horizontal ice translation=',enable_horizontal_translation
    write(*,*)'ice rotation=',enable_ice_rotation
    write(*,*)'second projection after rigid=',enable_second_projection_after_rigid
    write(*,*)'dt=',dt,' nsteps=',nsteps,' ranks=',nproc,' process grid=',dims
  end if
  sdiv=0.0_dp
  call print_diagnostics(0,0.0_dp)
  call save_vtk(0)

  ! Synchronise all MPI ranks and start wall-clock timing.
  ! Initialisation and the initial VTK output above are excluded.
  call MPI_BARRIER(comm_cart,error)
  wall_start=MPI_WTIME()

  do step=1,nsteps
    time_now=real(step,dp)*dt
    phi_old=phi;c_old=c;temp_old=temp;rho_old=rho

    theta=prescribed_contact_angle(real(step-1,dp)*dt)
    call update_ch(theta)
    call update_ac()
    call compute_phase_sources()
    call update_properties()
    if(enable_energy)call update_temperature()

    pres=0.0_dp
    if(enable_flow)then
      call momentum_predictor()
      call solve_pressure_and_correct(step)
      div_before_rigid=0.0_dp; div_after_rigid=0.0_dp
      if(enable_smooth_rigid_ice_projection)then
        if(step==1 .or. mod(step,max(print_every,1))==0)call global_divergence_error(div_before_rigid)
        call rigid_projection()
        if(step==1 .or. mod(step,max(print_every,1))==0)call global_divergence_error(div_after_rigid)
        if(enable_second_projection_after_rigid)call second_projection_after_rigid()
      end if
      if(step==1 .or. mod(step,max(print_every,1))==0)then
        pres=pressure_residual()
        if(myid==0 .and. enable_smooth_rigid_ice_projection)then
          write(*,'(A,2ES13.5)')' div_err before/after rigid = ',div_before_rigid,div_after_rigid
          if(enable_second_projection_after_rigid)then
            write(*,'(A,2ES13.5,A,ES13.5,A,ES13.5)')' div_err before/after second = ', &
                 last_second_div_before,last_second_div_after,' Qres=',last_second_res, &
                 ' max|du2|=',last_second_du_max
          end if
        end if
      end if
    else
      u=0.0_dp;v=0.0_dp;w=0.0_dp;p=0.0_dp
    end if

    if(step==1 .or. mod(step,max(print_every,1))==0)call print_diagnostics(step,pres)
    if(save_every>0 .and. mod(step,save_every)==0)call save_vtk(step)
    if(finite_every>0 .and. mod(step,finite_every)==0)then
      call finite_check(ok)
      if(.not.ok)then
        if(myid==0)write(*,*)'NaN/Inf detected at step ',step
        call MPI_ABORT(comm_cart,77,error)
      end if
    end if
  end do

  ! Synchronise all MPI ranks before stopping the timer so that the reported
  ! wall time corresponds to the slowest rank and is suitable for MPI scaling.
  call MPI_BARRIER(comm_cart,error)
  wall_end=MPI_WTIME()
  wall_elapsed=wall_end-wall_start

  if(myid==0)then
    write(*,*)'============================================================'
    write(*,'(A,F14.6,A)')'Total computation time = ',wall_elapsed,' s'
    if(nsteps>0)write(*,'(A,ES14.6,A)')'Average time per step  = ', &
         wall_elapsed/real(nsteps,dp),' s/step'
    write(*,*)'============================================================'
  end if

  if(save_every<=0 .or. mod(nsteps,max(save_every,1))/=0)call save_vtk(nsteps)
  call finalizempi()
end program phase_field_melting
