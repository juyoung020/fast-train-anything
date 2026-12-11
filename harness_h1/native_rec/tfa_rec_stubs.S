// tfa_rec_stubs.S - entry stubs of the native recorder runtime (x86-64, Win64 and SysV).
//
// g++ -finstrument-functions calls __cyg_profile_func_enter(this_fn, call_site) right after the
// instrumented function's prologue. The stubs add the instrumented function's stack pointer at the
// call (= our CFA) and its rbp, then tail-jump to the C++ implementation, so the implementation sees
// (fn, site, rsp_of_fn, rbp_of_fn) and returns straight into the instrumented function.
//
// tfa_tramp is the speed-build step counter: the runtime writes `call tfa_tramp` over the 5 leading
// NOPs that -fpatchable-function-entry left at the driver's entry. It keeps every argument register.
        .text
#if defined(_WIN32)
#define A3 %r8
#define A4 %r9
#else
#define A3 %rdx
#define A4 %rcx
#endif

        .globl __cyg_profile_func_enter
__cyg_profile_func_enter:
#if !defined(_WIN32)
        // SysV: args rdi, rsi -> impl(rdi, rsi, rdx, rcx)
#endif
        lea 8(%rsp), A3
        mov %rbp, A4
        jmp tfa_enter_impl

        .globl __cyg_profile_func_exit
__cyg_profile_func_exit:
        lea 8(%rsp), A3
        mov %rbp, A4
        jmp tfa_exit_impl

        .globl tfa_tramp
tfa_tramp:
        // on entry rsp = 0 mod 16 (driver entry had 8, our call pushed 8)
        push %rax
        push %rcx
        push %rdx
        push %rsi
        push %rdi
        push %r8
        push %r9
        push %r10
        push %r11            // 9 pushes: rsp = 8 mod 16
        sub $0xa8, %rsp      // 6 xmm (0x60) + shadow 0x20 + pad -> rsp = 0 mod 16
        movdqu %xmm0, 0x20(%rsp)
        movdqu %xmm1, 0x30(%rsp)
        movdqu %xmm2, 0x40(%rsp)
        movdqu %xmm3, 0x50(%rsp)
        movdqu %xmm4, 0x60(%rsp)
        movdqu %xmm5, 0x70(%rsp)
        call tfa_step_tick
        movdqu 0x20(%rsp), %xmm0
        movdqu 0x30(%rsp), %xmm1
        movdqu 0x40(%rsp), %xmm2
        movdqu 0x50(%rsp), %xmm3
        movdqu 0x60(%rsp), %xmm4
        movdqu 0x70(%rsp), %xmm5
        add $0xa8, %rsp
        pop %r11
        pop %r10
        pop %r9
        pop %r8
        pop %rdi
        pop %rsi
        pop %rdx
        pop %rcx
        pop %rax
        ret
