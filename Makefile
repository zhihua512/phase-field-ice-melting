# MPI Fortran compiler wrapper.
FC = mpif90

FFLAGS := -O3 -ffree-line-length-none -mcmodel=large -fdefault-real-8 -cpp
BIG := -mcmodel=medium
DBG :=
PROF :=
OMP :=

# Optional debugging only; do not use for production timing.
DEBUG_BOUNDS_FLAGS := -fbounds-check

# 2DECOMP&FFT
include libs/2decomp_fft/src/Makefile.inc
INCLUDE = -I libs/2decomp_fft/include
LIB = -L libs/2decomp_fft/lib -l2decomp_fft -L libs/fft/lib -lfft

TARGET = PFMICE

SRC = constants.f90 \
      vars.f90 \
      parallel.f90 \
      boundary.f90 \
      operators.f90 \
      initial.f90 \
      phasefield.f90 \
      physics.f90 \
      momentum.f90 \
      prefft.f90 \
      fastsolver.f90 \
      pressure.f90 \
      rigid_body.f90 \
      vtk_output.f90 \
      diagnostics.f90 \
      main.f90

OBJ = $(SRC:.f90=.o)

all: $(TARGET)

$(TARGET): $(OBJ)
	$(FC) $(FFLAGS) $(BIG) $(DBG) $(PROF) $(OMP) -o $@ $(OBJ) $(LIB)

# Build the required libraries from source.
libraries:
	mkdir -p libs/fft/lib libs/2decomp_fft/include libs/2decomp_fft/lib
	cd libs/fft; $(FC) $(FFLAGS) $(BIG) $(DBG) $(PROF) $(OMP) -c fft.f; ar qc libfft.a fft.o; mv -f libfft.a lib/; cd ../../
	cd libs/2decomp_fft/src/; $(MAKE); cd ../../../

%.o: %.f90
	$(FC) $(INCLUDE) $(FFLAGS) $(BIG) $(DBG) $(PROF) $(OMP) -c $< -o $@

.PHONY: all clean libraries veryclean

clean:
	rm -f *.o *.mod $(TARGET)

veryclean: clean
	rm -f libs/fft/fft.o libs/fft/lib/libfft.a
	cd libs/2decomp_fft/src/ && $(MAKE) clean
