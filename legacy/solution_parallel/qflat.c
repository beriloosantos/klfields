#include <stdlib.h>
#include <stdio.h>

int main() {
    // Exemplo de Q_vec
    double Q_vec[] = {0.5, 0.8, 0.6}; // Elementos fora da diagonal
    int n_pts = 3; // Tamanho da matriz (n x n)

    // Alocar memória para Q_flat
    double* Q_flat = (double*)malloc(n_pts * n_pts * sizeof(double));

    // Construir Q_flat a partir de Q_vec
    // Preencher diagonal principal
    for (int i = 0; i < n_pts; i++) {
        Q_flat[i * n_pts + i] = 1.0; // Autocorrelação padrão
    }

    // Preencher parte triangular inferior e garantir simetria
    int idx = 0;
    for (int i = 1; i < n_pts; i++) {
        for (int j = 0; j < i; j++) {
            Q_flat[i * n_pts + j] = Q_vec[idx];  // Parte inferior
            Q_flat[j * n_pts + i] = Q_vec[idx];  // Simetria
            idx++;
        }
    }

    // Imprimir a matriz Q_flat
    printf("Matriz Q:\n");
    for (int i = 0; i < n_pts; i++) {
        for (int j = 0; j < n_pts; j++) {
            printf("%.2f ", Q_flat[i * n_pts + j]);
        }
        printf("\n");
    }

    // Liberar memória
    free(Q_flat);

    return 0;
}
