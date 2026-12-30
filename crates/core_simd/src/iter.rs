use crate::simd::Simd;
use core::{
    iter::{Product, Sum},
    ops::{Add, Mul},
};

macro_rules! impl_traits {
    { $type:ty, $zero:literal } => {
        impl<const N: usize> Sum<Self> for Simd<$type, N>
        {
            #[inline]
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Simd::splat($zero), Add::add)
            }
        }

        impl<const N: usize> Product<Self> for Simd<$type, N>
        {
            #[inline]
            fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Simd::splat(1 as $type), Mul::mul)
            }
        }

        impl<'a, const N: usize> Sum<&'a Self> for Simd<$type, N>
        {
            #[inline]
            fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
                iter.fold(Simd::splat($zero), Add::add)
            }
        }

        impl<'a, const N: usize> Product<&'a Self> for Simd<$type, N>
        {
            #[inline]
            fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
                iter.fold(Simd::splat(1 as $type), Mul::mul)
            }
        }
    }
}

// The neutral element of float addition is -0.0: `0.0 + -0.0` is `0.0`, but `-0.0 + x` is `x`.
impl_traits! { f32, -0.0 }
impl_traits! { f64, -0.0 }
impl_traits! { u8, 0 }
impl_traits! { u16, 0 }
impl_traits! { u32, 0 }
impl_traits! { u64, 0 }
impl_traits! { usize, 0 }
impl_traits! { i8, 0 }
impl_traits! { i16, 0 }
impl_traits! { i32, 0 }
impl_traits! { i64, 0 }
impl_traits! { isize, 0 }
