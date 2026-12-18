; matmul_tiled: compiled by emberc from Ember-C
; args = [A, B, C, n, tshift]
        S2R r6, %args
        LDW r1, 0(r6)           ; A
        LDW r2, 4(r6)           ; B
        LDW r3, 8(r6)           ; C
        LDW r4, 12(r6)          ; n
        LDW r5, 16(r6)          ; tshift
        ; shared float As[64] at byte offset 0
        ; shared float Bs[64] at byte offset 256
        ; 8: int tx = tid() & 7;                       // column inside the tile
        S2R r7, %tid
        ANDI r6, r7, 7
        ; 9: int ty = tid() >> 3;                      // row inside the tile
        S2R r8, %tid
        SRAI r7, r8, 3
        ; 10: int row = (wgid() >> tshift) * 8 + ty;
        S2R r9, %wgid
        SRA r10, r9, r5
        ADDI r9, r0, 8
        MAD r8, r10, r9, r7
        ; 11: int col = (wgid() & ((1 << tshift) - 1)) * 8 + tx;
        S2R r10, %wgid
        ADDI r11, r0, 1
        SHL r12, r11, r5
        ADDI r11, r12, -1
        AND r12, r10, r11
        ADDI r10, r0, 8
        MAD r9, r12, r10, r6
        ; 12: float acc = 0.0;
        ADDI r10, r0, 0
        ; 13: for (int t = 0; t < n; t += 8) {
        ADDI r11, r0, 0
        ; 13: for (int t = 0; t < n; t += 8) {
        SSY done3
top1:
        SLT r12, r11, r4
        BZ r12, leave2
        ; 14: As[ty * 8 + tx] = A[row * n + t + tx];
        ADDI r12, r0, 8
        MAD r13, r7, r12, r6
        SHLI r12, r13, 2
        MAD r13, r8, r4, r11
        ADD r14, r13, r6
        SHLI r13, r14, 2
        ADD r13, r1, r13
        LDW r14, 0(r13)
        STS r14, 0(r12)
        ; 15: Bs[ty * 8 + tx] = B[(t + ty) * n + col];
        ADDI r12, r0, 8
        MAD r13, r7, r12, r6
        SHLI r12, r13, 2
        ADD r13, r11, r7
        MAD r14, r13, r4, r9
        SHLI r13, r14, 2
        ADD r13, r2, r13
        LDW r14, 0(r13)
        STS r14, 256(r12)
        ; 16: barrier();                            // tiles complete before anyone reads
        BAR
        ; 17: for (int k = 0; k < 8; k += 1) {
        ADDI r12, r0, 0
        ; 17: for (int k = 0; k < 8; k += 1) {
        SSY done6
top4:
        SLTI r13, r12, 8
        BZ r13, leave5
        ; 18: acc = acc + As[ty * 8 + k] * Bs[k * 8 + tx];
        ADDI r13, r0, 8
        MAD r14, r7, r13, r12
        SHLI r13, r14, 2
        LDS r14, 0(r13)
        ADDI r13, r0, 8
        MAD r15, r12, r13, r6
        SHLI r13, r15, 2
        LDS r15, 256(r13)
        FFMA r10, r14, r15, r10
        ; 17: for (int k = 0; k < 8; k += 1) {
        ADDI r12, r12, 1
        JMP top4
leave5:
        SYNC
done6:
        ; 20: barrier();                            // everyone done before the next load
        BAR
        ; 13: for (int t = 0; t < n; t += 8) {
        ADDI r11, r11, 8
        JMP top1
leave2:
        SYNC
done3:
        ; 22: C[row * n + col] = acc;
        MAD r11, r8, r4, r9
        SHLI r12, r11, 2
        ADD r12, r3, r12
        STW r10, 0(r12)
        EXIT
