#![cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

#[no_mangle]
pub unsafe extern "C" fn cmul_phase_f64x2(psi: *mut f64, phase: *const f64, n: usize) {
    for k in 0..n {
        let ptr_a = psi.add(k * 2) as *mut v128;
        let ptr_b = phase.add(k * 2) as *const v128;
        let va = v128_load(ptr_a);
        let vb = v128_load(ptr_b);
        let va_re = i64x2_shuffle::<0, 0>(va, va);
        let va_im = i64x2_shuffle::<1, 1>(va, va);
        let vb_alt = i64x2_shuffle::<1, 2>(f64x2_neg(vb), vb);
        let res = f64x2_add(f64x2_mul(va_re, vb), f64x2_mul(va_im, vb_alt));
        v128_store(ptr_a, res);
    }
}

#[no_mangle]
pub unsafe extern "C" fn prob_norm_f64x2(psi: *const f64, n: usize) -> f64 {
    let mut acc = f64x2_splat(0.0);
    for k in 0..n {
        let v = v128_load(psi.add(k * 2) as *const v128);
        acc = f64x2_add(acc, f64x2_mul(v, v));
    }
    f64x2_extract_lane::<0>(acc) + f64x2_extract_lane::<1>(acc)
}
