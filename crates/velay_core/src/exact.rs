//! The curves of trigonometry and growth, the same to the last bit on every machine.
//!
//! `f32::sin` and its relatives ask the system's own library, and Windows, macOS, Linux, phones and
//! browsers each round the last digit their own way. That is nothing to look at and everything to a
//! simulation: a match between two kinds of machine, or a recording played back on another, drifts
//! apart from the first digit that differs. Whatever writes to the world uses these instead. (Sums,
//! products, division, square roots and `glam`'s rotations are the same everywhere already.)

/// The sine of `x` radians.
pub fn sin(x: f32) -> f32 {
    libm::sinf(x)
}

/// The cosine of `x` radians.
pub fn cos(x: f32) -> f32 {
    libm::cosf(x)
}

/// The tangent of `x` radians.
pub fn tan(x: f32) -> f32 {
    libm::tanf(x)
}

/// The angle of the direction `(x, y)`, in radians.
pub fn atan2(y: f32, x: f32) -> f32 {
    libm::atan2f(y, x)
}

/// e to the power of `x`.
pub fn exp(x: f32) -> f32 {
    libm::expf(x)
}

/// 2 to the power of `x`.
pub fn exp2(x: f32) -> f32 {
    libm::exp2f(x)
}

/// `x` to the power of `y`.
pub fn powf(x: f32, y: f32) -> f32 {
    libm::powf(x, y)
}

/// The sine of `x` radians, in double precision (for clocks that run long).
pub fn sin64(x: f64) -> f64 {
    libm::sin(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_machine_gets_these_very_numbers() {
        let got = [sin(1.1), cos(2.3), atan2(0.3, -0.7), exp(-0.1667), exp2(-3.7), powf(1.81, 1.5)].map(f32::to_bits);
        assert_eq!(got, BITS, "{got:#x?}");
        let turn =
            glam::Quat::from_rotation_y(0.7).slerp(glam::Quat::from_euler(glam::EulerRot::YXZ, 2.0, 0.4, -0.3), 0.3);
        let turned = turn.normalize() * glam::Vec3::new(0.3, -1.7, 2.9);
        assert_eq!(turned.to_array().map(f32::to_bits), TURNED, "{:#x?}", turned.to_array().map(f32::to_bits));
        assert_eq!(sin64(1234.5).to_bits(), BITS64, "{:#x}", sin64(1234.5).to_bits());
    }

    const BITS: [u32; 6] = [0x3f64262b, 0xbf2a9110, 0x402f261b, 0x3f58b12d, 0x3d9d9624, 0x401bd8c6];
    const TURNED: [u32; 3] = [0x401f06b3, 0xbff77696, 0x3f9b9f73];
    const BITS64: u64 = 0x3fc29c531dfd031b;
}
