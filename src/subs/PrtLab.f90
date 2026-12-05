#include "util.fh"
!
!	PrtLab.f90
!	new_quick
!
!	Created by Yipu Miao on 2/23/11.
!	Copyright 2011 University of Florida. All rights reserved.
!   This subroutine is from Wei Li, Nanjing University

!-----------------------------------------------------------
! PrtLab
!-----------------------------------------------------------
!Li Wei write Ktmp(kk) into line: eg. "1,3,5-8,2*0,9"
!
! A list that does not fit in line ends in '...'. Nothing used to check:
! a scattered atom list (the subsystems of any three-dimensional system
! with atom-based divide and conquer cores) wrote past the end of line,
! corrupting whatever followed it in memory; on a 192-atom water cluster
! inidivcon hung while printing its subsystem table.
!-----------------------------------------------------------
subroutine PrtLab(line,kk,Ktmp)
  integer Ktmp(kk)
  logical endrun
  character ch,ch2,line*(*),line1*100,line2*100
  parameter (ch=',',ch2='-')

  line=' '; ini=1; fc=1

  ! An empty list is a real case, not a caller error: a fragment whose nearest
  ! neighbour lies beyond the buffer radius has no buffer atoms at all, which is
  ! what an isolated water or ion in a sparse box looks like. Ktmp is then a zero
  ! length array and Ktmp(1) is out of bounds, so the blank line is the answer.
  if (kk.le.0) return

  write(line1,*) Ktmp(1)
  call EffChar(line1,1,100,k1,k2)
  if (ini+k2-k1 > len(line)) goto 900
  line(ini:ini+k2-k1)=line1(k1:k2)
  ini=ini+k2-k1+1
  nz=0
  ! The Ktmp(2) test only makes sense with a second element to look at; a one
  ! element list read past the end of the array.
  if (kk.ge.2) then
     if (Ktmp(1)==0.and.Ktmp(2)==0) then
        fc=0; nz=1; ini=1
     endif
  endif

  do 110 i=2,kk
     write(line1,*) Ktmp(i)
     call EffChar(line1,1,100,k1,k2)
     if (Ktmp(i)-Ktmp(i-1)==1) then
        ! Fortran does not guarantee short-circuit .or., so Ktmp(i+1) must not
        ! appear in the same expression as the i==kk test: on the last element
        ! it reads one past the end of the array.
        if (i==kk) then
           endrun=.true.
        else
           endrun=(Ktmp(i+1)-Ktmp(i).ne.1)
        endif
        if (endrun) then
           if (ini+k2-k1+1 > len(line)) goto 900
           line(ini:ini+k2-k1+1)=ch2//line1(k1:k2)
           ini=ini+k2-k1+2
        endif
     elseif (Ktmp(i)==0) then
        nz=nz+1
        if (i==kk) then
           if (nz==1) then
              if (ini+1 > len(line)) goto 900
              line(ini:ini+1)=ch//'0'; ini=ini+2
           else
              write(line2,*) nz; call EffChar(line2,1,100,k3,k4)
              if (fc==1) then  ! 2005.01.09 add
                 if (ini+k4-k3+3 > len(line)) goto 900
                 line(ini:ini+k4-k3+3)=ch//line2(k3:k4)//'*0'
                 ini=ini+k4-k3+4; exit
              else
                 if (ini+k4-k3+2 > len(line)) goto 900
                 line(ini:ini+k4-k3+2)=line2(k3:k4)//'*0'
                 ini=ini+k4-k3+3; fc=1; exit
              endif
           endif
        else
           if (Ktmp(i+1).ne.0.and.nz==1) then
              if (ini+1 > len(line)) goto 900
              line(ini:ini+1)=ch//'0'; ini=ini+2; nz=0
           elseif (Ktmp(i+1).ne.0.and.nz.ne.1) then
              write(line2,*) nz; call EffChar(line2,1,100,k3,k4)
              if (fc==1) then  ! 2005.01.09 add
                 if (ini+k4-k3+3 > len(line)) goto 900
                 line(ini:ini+k4-k3+3)=ch//line2(k3:k4)//'*0'
                 ini=ini+k4-k3+4; nz=0
              else
                 if (ini+k4-k3+2 > len(line)) goto 900
                 line(ini:ini+k4-k3+2)=line2(k3:k4)//'*0'
                 ini=ini+k4-k3+3; nz=0; fc=1
              endif
           endif
        endif
     else
        if (ini+k2-k1+1 > len(line)) goto 900
        line(ini:ini+k2-k1+1)=ch//line1(k1:k2)
        ini=ini+k2-k1+2
     endif
110 enddo
  return

  ! out of room: mark the line as truncated
900 if (len(line) >= 3) line(len(line)-2:len(line))='...'

end subroutine PrtLab
