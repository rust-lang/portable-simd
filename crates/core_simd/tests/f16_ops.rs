#![feature(portable_simd)]
#![feature(f16)]
#![expect(internal_features)]
#![feature(cfg_target_has_reliable_f16_f128)]
#![allow(unused_features)]
#[macro_use]
mod ops_macros;

// FIXME: some f16 operations cause rustc to hang on wasm simd
// https://github.com/llvm/llvm-project/issues/189251
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[cfg(target_has_reliable_f16_math)]
impl_float_tests! { f16, i16 }

#[test]
#[cfg(target_has_reliable_f16_math)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn to_bytes() {
    use core_simd::simd::{Simd, ToBytes, num::SimdFloat};

    // Negative zero, a subnormal, a finite normal and a NaN with a payload.
    let bits = [0x8000u16, 0x0001, 0x3c00, 0x7e42];
    let v = Simd::<f16, 4>::from_bits(Simd::from_array(bits));
    let ne = v.to_ne_bytes();
    let be = v.to_be_bytes();
    let le = v.to_le_bytes();
    assert_eq!(ne.to_array(), bits.map(u16::to_ne_bytes).as_flattened());
    assert_eq!(be.to_array(), bits.map(u16::to_be_bytes).as_flattened());
    assert_eq!(le.to_array(), bits.map(u16::to_le_bytes).as_flattened());
    assert_eq!(Simd::<f16, 4>::from_ne_bytes(ne).to_bits(), v.to_bits());
    assert_eq!(Simd::<f16, 4>::from_be_bytes(be).to_bits(), v.to_bits());
    assert_eq!(Simd::<f16, 4>::from_le_bytes(le).to_bits(), v.to_bits());
}
