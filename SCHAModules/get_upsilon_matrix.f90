! by LORENZO MONACELLI
! 
!
! This subroutine computes the upsilon matrix
! It is the inverse of the 
!
subroutine get_upsilon_matrix(nmodes, nat, ntyp, wr, epols, trans, mass, ityp, T, ups, classical)
  implicit none
  integer, intent(in) :: nmodes, nat, ntyp
  !
  ! The number of modes
  ! The number of atoms
  ! The number of different types
  !

  double precision, dimension(nmodes), intent(in) :: wr
  !
  ! The frequencies (in Ha) used to compute upsilon matrix
  !

  double precision, dimension(3*nat, nmodes), intent(in) :: epols
  !
  ! Polarization vectors
  !

  logical, dimension(nmodes), intent(in) :: trans
  ! True if the mode is a translation, false otherwise

  double precision, dimension(ntyp), intent(in) :: mass
  ! Mass of each type of atoms in the structure
  
  integer, dimension(nat), intent(in) :: ityp
  ! Type of each atom in the structure
  
  double precision, intent(in) :: T
  ! Temperature in K

  double precision, dimension(3*nat, 3*nat), intent(out) :: ups
  !
  ! The output upsilon matrix in bohr^-2
  !

  logical, intent(in), optional :: classical
  !
  ! If true, use classical statistics (Boltzmann) instead of quantum (Bose-Einstein).
  ! In the classical limit the upsilon matrix is
  !   Upsilon_ab = sqrt(M_a M_b) sum_mu omega_mu^2 / (k_B T) e_mu^a e_mu^b,
  ! i.e. the inverse of the classical covariance <u_a u_b> = k_B T / omega^2.
  !

  ! --------------------------------- END OF INPUT DEFINITION -----------------------------
  double precision, parameter :: K_to_Ha =  6.336857346553283d-06 / 2
  integer :: i, j, k
  double precision :: eigenvalue, nb
  logical :: is_classical

  is_classical = .false.
  if (present(classical)) is_classical = classical

  if (is_classical .and. T .le. 0.01d0) then
     stop "Error: classical statistics requires T > 0"
  end if
  
  ups = 0.0d0
  do i = 1, nmodes
     ! Avoid translational modes
     if (trans(i)) cycle
     !print *, "CYCLE", i
     !print *, "WR", wr(i)
     
     eigenvalue = 2 * wr(i)

     if (T .gt. 0.01) then
        if (is_classical) then
           ! Classical limit: 2*omega/(2*kT/(hbar*omega)) = omega^2/(kT)
           eigenvalue = wr(i)**2 / (T * K_to_Ha)
        else
           nb = 1 / (dexp(wr(i) / (T * K_to_Ha)) - 1)
           eigenvalue = eigenvalue / (1 + 2*nb)
        end if
     end if
     !print *, "EIGVAL:", eigenvalue

     do j = 1, 3*nat
        do k= 1, 3*nat
           !print *, "= J:",j, "K:", k, "ITYP_INDEX:", 1 + (k-1)/3, "ITYP:", ityp(1 + (k-1)/3)
           !call flush()
           ups(j,k) = ups (j, k) + eigenvalue * epols(j,i) * epols(k,i) * &
               dsqrt(mass(ityp(1+ (j-1) / 3)) * mass(ityp(1 + (k-1)/3)))
        end do
     end do
  end do
end subroutine get_upsilon_matrix
