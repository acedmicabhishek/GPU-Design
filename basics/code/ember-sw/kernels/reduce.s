; reduce: integer sum of in[0..n-1] with a shared-memory tree
; args = [in, n, partial, total]
;   partial[wgid] = sum of this workgroup's elements
;   total[0]     += that sum (ATOMADD), so total[0] ends up as the grand total
; WG_SIZE must be a power of two (8, 16, 32 or 64); the host zeroes total[0].
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
        S2R   r5, %args
        LDW   r6, 4(r5)             ; n
; ---- x = (i < n) ? in[i] : 0 ----------------------------------------
        MOV   r8, r0                ; x = 0
        SLT   r7, r4, r6            ; r7 = (i < n)
        SSY   loaded
        BZ    r7, noload
        LDW   r9, 0(r5)             ; in
        SHLI  r10, r4, 2
        ADD   r10, r9, r10
        LDW   r8, 0(r10)            ; x = in[i]
        SYNC
noload: SYNC
loaded: SHLI  r11, r3, 2            ; my shared-memory slot: tid * 4
        STS   r8, 0(r11)            ; sh[tid] = x
        BAR                         ; every slot is written before anyone reads
; ---- tree: for (s = ntid / 2; s > 0; s >>= 1) ------------------------
        SHRI  r12, r2, 1            ; s = ntid / 2
step:   SLT   r7, r3, r12           ; r7 = (tid < s)
        SSY   stepend
        BZ    r7, idle              ; threads with tid >= s sit this step out
        SHLI  r13, r12, 2
        ADD   r13, r11, r13         ; byte address of sh[tid + s]
        LDS   r14, 0(r13)
        LDS   r15, 0(r11)
        ADD   r15, r15, r14
        STS   r15, 0(r11)           ; sh[tid] += sh[tid + s]
        SYNC
idle:   SYNC
stepend: BAR                        ; finish this level before the next one reads it
        SHRI  r12, r12, 1           ; s >>= 1
        BNZ   r12, step             ; uniform branch (same s in every lane): no SSY needed
; ---- thread 0 publishes the result ------------------------------------
        SSY   fin
        BNZ   r3, notzero           ; every thread except tid 0 skips
        LDS   r16, 0(r0)            ; sum = sh[0]
        LDW   r17, 8(r5)            ; partial
        SHLI  r18, r1, 2
        ADD   r17, r17, r18
        STW   r16, 0(r17)           ; partial[wgid] = sum
        LDW   r19, 12(r5)           ; total
        ATOMADD r0, r19, r16        ; total[0] += sum (old value discarded into r0)
        SYNC
notzero: SYNC
fin:    EXIT
