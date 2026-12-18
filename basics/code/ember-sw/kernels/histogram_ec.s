; histogram: compiled by emberc from Ember-C
; args = [data, n, bins, mask]
        S2R r5, %args
        LDW r1, 0(r5)           ; data
        LDW r2, 4(r5)           ; n
        LDW r3, 8(r5)           ; bins
        LDW r4, 12(r5)          ; mask
        ; 4: int i = wgid() * ntid() + tid();
        S2R r6, %wgid
        S2R r7, %ntid
        S2R r8, %tid
        MAD r5, r6, r7, r8
        ; 5: if (i < n) {
        SLT r6, r5, r2
        SSY join1
        BZ r6, else2
        ; 6: atomic_add(bins, data[i] & mask, 1);
        SHLI r6, r5, 2
        ADD r6, r1, r6
        LDW r7, 0(r6)
        AND r6, r7, r4
        SHLI r7, r6, 2
        ADD r7, r3, r7
        ADDI r6, r0, 1
        ATOMADD r8, r7, r6
        SYNC
else2:
        SYNC
join1:
        EXIT
