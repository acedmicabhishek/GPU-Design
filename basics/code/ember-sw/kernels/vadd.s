; vadd: C[i] = A[i] + B[i] for i < n
; args = [A, B, C, n]   (the reference kernel of the Ember spec)
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
        S2R   r5, %args
        LDW   r6, 12(r5)            ; n
        SLT   r7, r4, r6            ; r7 = (i < n)
        SSY   done
        BZ    r7, skip              ; lanes with i >= n skip the body
        LDW   r8, 0(r5)             ; A
        LDW   r9, 4(r5)             ; B
        LDW   r10, 8(r5)            ; C
        SHLI  r11, r4, 2            ; byte offset = i * 4
        ADD   r12, r8, r11
        LDW   r13, 0(r12)           ; A[i]
        ADD   r12, r9, r11
        LDW   r14, 0(r12)           ; B[i]
        FADD  r15, r13, r14
        ADD   r12, r10, r11
        STW   r15, 0(r12)           ; C[i] = A[i] + B[i]
        SYNC
skip:   SYNC
done:   EXIT
