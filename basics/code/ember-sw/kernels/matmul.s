; matmul: C = A x B for N x N FP32 matrices, row-major, N = 8..64 and a multiple of 8
; args = [A, B, C, N]; launch N workgroups of N threads:
;   workgroup index = row of C, thread index = column of C
        S2R   r1, %wgid             ; row
        S2R   r2, %tid              ; col
        S2R   r3, %args
        LDW   r4, 0(r3)             ; A
        LDW   r5, 4(r3)             ; B
        LDW   r6, 8(r3)             ; C
        LDW   r7, 12(r3)            ; N
        SHLI  r8, r7, 2             ; row stride in bytes = N * 4
        MUL   r9, r1, r8            ; row * N * 4
        ADD   r10, r4, r9           ; pa = &A[row][0]   (same for every lane: broadcast)
        SHLI  r11, r2, 2
        ADD   r12, r5, r11          ; pb = &B[0][col]   (consecutive lanes: coalesced)
        MOV   r13, r0               ; acc = 0.0 (the bit pattern of +0.0 is 0)
        MOV   r14, r7               ; k = N
loop:   LDW   r15, 0(r10)           ; A[row][k]
        LDW   r16, 0(r12)           ; B[k][col]
        FFMA  r13, r15, r16, r13    ; acc += A[row][k] * B[k][col]
        ADDI  r10, r10, 4           ; next element of A's row
        ADD   r12, r12, r8          ; next row of B
        ADDI  r14, r14, -1
        BNZ   r14, loop             ; uniform: every lane has the same N
        ADD   r17, r6, r9
        ADD   r17, r17, r11         ; &C[row][col]
        STW   r13, 0(r17)
        EXIT
