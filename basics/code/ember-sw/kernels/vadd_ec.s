; vadd: compiled by emberc from Ember-C
; args = [a, b, c, n]
        S2R r5, %args
        LDW r1, 0(r5)           ; a
        LDW r2, 4(r5)           ; b
        LDW r3, 8(r5)           ; c
        LDW r4, 12(r5)          ; n
        ; 3: int i = wgid() * ntid() + tid();
        S2R r6, %wgid
        S2R r7, %ntid
        S2R r8, %tid
        MAD r5, r6, r7, r8
        ; 4: if (i < n) {
        SLT r6, r5, r4
        SSY join1
        BZ r6, else2
        ; 5: c[i] = a[i] + b[i];
        SHLI r6, r5, 2
        ADD r6, r3, r6
        SHLI r7, r5, 2
        ADD r7, r1, r7
        LDW r8, 0(r7)
        SHLI r7, r5, 2
        ADD r7, r2, r7
        LDW r9, 0(r7)
        FADD r7, r8, r9
        STW r7, 0(r6)
        SYNC
else2:
        SYNC
join1:
        EXIT
