; collatz: compiled by emberc from Ember-C
; args = [start, steps, n]
        S2R r4, %args
        LDW r1, 0(r4)           ; start
        LDW r2, 4(r4)           ; steps
        LDW r3, 8(r4)           ; n
        ; 4: int i = wgid() * ntid() + tid();
        S2R r5, %wgid
        S2R r6, %ntid
        S2R r7, %tid
        MAD r4, r5, r6, r7
        ; 5: if (i < n) {
        SLT r5, r4, r3
        SSY join1
        BZ r5, else2
        ; 6: int x = start[i];
        SHLI r6, r4, 2
        ADD r6, r1, r6
        LDW r5, 0(r6)
        ; 7: int count = 0;
        ADDI r6, r0, 0
        ; 8: while (x > 1) {
        SSY done5
top3:
        ADDI r7, r0, 1
        SLT r8, r7, r5
        BZ r8, leave4
        ; 9: if (x & 1) {
        ANDI r7, r5, 1
        SSY join6
        BZ r7, else7
        ; 10: x = 3 * x + 1;
        ADDI r7, r0, 3
        ADDI r8, r0, 1
        MAD r5, r7, r5, r8
        SYNC
else7:
        ; 12: x = x >> 1;
        SRAI r5, r5, 1
        SYNC
join6:
        ; 14: count += 1;
        ADDI r6, r6, 1
        JMP top3
leave4:
        SYNC
done5:
        ; 16: steps[i] = count;
        SHLI r7, r4, 2
        ADD r7, r2, r7
        STW r6, 0(r7)
        SYNC
else2:
        SYNC
join1:
        EXIT
