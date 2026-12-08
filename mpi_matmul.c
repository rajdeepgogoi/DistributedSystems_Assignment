#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 512  // Matrix dimension (must be divisible by number of processes)

void initialize_matrices(double *A, double *B, int n) {
    for (int i = 0; i < n * n; i++) {
        A[i] = 1.0;
        B[i] = 2.0;
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    double *A = NULL, *B = NULL, *C = NULL;
    double *local_A, *local_C;
    double start_time, end_time;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Ensure N is evenly divisible by the number of processes
    if (N % size != 0) {
        if (rank == 0) {
            fprintf(stderr, "Error: Matrix size N (%d) must be divisible by process count (%d).\n", N, size);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int rows_per_proc = N / size;

    // Allocate memory for full Matrix B on all processes, and A & C on root
    B = (double *)malloc(N * N * sizeof(double));
    local_A = (double *)malloc(rows_per_proc * N * sizeof(double));
    local_C = (double *)malloc(rows_per_proc * N * sizeof(double));

    if (rank == 0) {
        A = (double *)malloc(N * N * sizeof(double));
        C = (double *)malloc(N * N * sizeof(double));
        initialize_matrices(A, B, N);
    }

    // Synchronize processes before starting the timer
    MPI_Barrier(MPI_COMM_WORLD);
    start_time = MPI_Wtime();

    // 1. Broadcast entire Matrix B to all processes
    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 2. Scatter equal row blocks of Matrix A to all processes
    MPI_Scatter(A, rows_per_proc * N, MPI_DOUBLE,
                local_A, rows_per_proc * N, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    // 3. Local matrix multiplication: local_C = local_A * B
    for (int i = 0; i < rows_per_proc; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) {
                sum += local_A[i * N + k] * B[k * N + j];
            }
            local_C[i * N + j] = sum;
        }
    }

    // 4. Gather computed row blocks back into Matrix C on root
    MPI_Gather(local_C, rows_per_proc * N, MPI_DOUBLE,
               C, rows_per_proc * N, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    end_time = MPI_Wtime();

    // Verify result and print execution time on root
    if (rank == 0) {
        printf("Matrix Size: %d x %d | Processes: %d\n", N, N, size);
        printf("Execution Time: %f seconds\n", end_time - start_time);
        printf("Sample Verification C[0][0] = %.2f (Expected: %.2f)\n", C[0], N * 2.0);

        free(A);
        free(C);
    }

    free(B);
    free(local_A);
    free(local_C);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
