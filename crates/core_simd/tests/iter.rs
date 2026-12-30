#![feature(portable_simd)]

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test_configure!(run_in_browser);

use core_simd::simd::f32x4;

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn float_sum_keeps_negative_zero() {
    let bits = |v: f32x4| v.to_array().map(f32::to_bits);
    let zero = f32x4::splat(-0.0);

    // Same as the scalar `Sum`, which also starts at -0.0.
    assert_eq!([-0.0f32].iter().sum::<f32>().to_bits(), (-0.0f32).to_bits());
    assert_eq!(bits([zero].iter().sum()), bits(zero));
    assert_eq!(bits([zero, zero].into_iter().sum()), bits(zero));
}
