# Distributed Matrix Multiplication Using MPI in C

A parallel implementation of square matrix multiplication ($C = A \times B$) across distributed-memory processes using the **Message Passing Interface (MPI)** in C.

## Overview
* **Partitioning Strategy:** Row-wise striped decomposition.
* **Communication:** Matrix $B$ is broadcast (`MPI_Bcast`) to all processes, rows of Matrix $A$ are distributed (`MPI_Scatter`), and partial products are collected (`MPI_Gather`) at Rank 0.
* **Benchmarking:** Measures wall-clock execution time using `MPI_Wtime()` and verifies output accuracy against expected values.

## Prerequisites
* GCC or compatible C compiler
* MPI implementation (e.g., OpenMPI or MPICH)

## Build & Run

```bash
# Compile
mpicc -O2 mpi_matmul.c -o mpi_matmul

# Run with 4 processes
mpirun -np 4 ./mpi_matmul
